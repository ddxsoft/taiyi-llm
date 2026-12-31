use std::{
    collections::{BTreeMap, VecDeque},
    pin::Pin,
    sync::Arc,
};

use futures_util::{stream, Stream, StreamExt};
use taiyi_llm_adapters::{
    AnthropicDriver, AnthropicDriverConfig, OpenAiCompatibleDriver, OpenAiCompatibleDriverConfig,
};
use taiyi_llm_catalog::{
    parse_model_catalog_json, select_catalog_routes, CapabilityRequirement, CatalogCostEstimator,
    ModelCatalog, RouteSelectionRequest,
};
use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmDriver, LlmError, LlmFinishReason, LlmMessage,
    LlmRequest, LlmResponse, LlmResponseFormat, LlmStreamEvent, LlmToolCall, LlmUsage,
    LlmUsageSource,
};
use taiyi_llm_eval::{
    parse_dataset_json, CaseScoreRecord, EvalCase, EvalExecutionMode, EvalExpectation,
    EvalRunConfig, EvalRunner, EvalScorer, EvalTarget, ExpectationDispatchScorer, JsonFieldSpec,
    JsonFieldType, JsonObjectSchema, JsonSchemaScorer, ReplayAnalyzer, ReplayGroupBy,
    ToolCallExpectation, ToolCallScorer,
};
use taiyi_llm_observe::{
    BoundedChannelEventSink, ExecutionEvent, ExecutionEventKind, ExecutionEventSink,
    ExecutionOutcome, ExecutionPolicyMetadata, FanoutExecutionEventSink,
    RecordingExecutionEventSink,
};
use taiyi_llm_reliable::{LlmDriverFactory, LlmFallbackPolicy, LlmRoute, ReliableLlmDriverBuilder};
use wiremock::{
    matchers::{body_partial_json, method, path},
    Mock, MockServer, ResponseTemplate,
};

#[derive(Clone)]
struct SingleDriverFactory {
    driver: Arc<dyn LlmDriver>,
}

#[async_trait::async_trait]
impl LlmDriverFactory for SingleDriverFactory {
    async fn build_driver(&self, _route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        Ok(Arc::clone(&self.driver))
    }
}

#[derive(Clone)]
struct ToolFixtureStreamDriver {
    responses: Vec<LlmResponse>,
}

#[async_trait::async_trait]
impl LlmDriver for ToolFixtureStreamDriver {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse, LlmError> {
        Ok(self.pick(&req))
    }

    fn stream(
        &self,
        req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let resp = self.pick(&req);
        let mut events = vec![Ok(LlmStreamEvent::MessageStart)];
        for block in resp.message.content {
            if let LlmContentBlock::Text(text) = block {
                events.push(Ok(LlmStreamEvent::TextDelta(text)));
            }
        }
        for call in resp.message.tool_calls {
            let args = call.arguments_json.to_string();
            events.push(Ok(LlmStreamEvent::ToolCallStart {
                id: call.id.clone(),
                name: call.name,
            }));
            events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                id: call.id.clone(),
                delta: args,
            }));
            events.push(Ok(LlmStreamEvent::ToolCallEnd { id: call.id }));
        }
        if let Some(usage) = resp.usage {
            events.push(Ok(LlmStreamEvent::Usage(usage)));
        }
        events.push(Ok(LlmStreamEvent::MessageEnd {
            finish_reason: resp.finish_reason,
        }));
        Box::pin(stream::iter(VecDeque::from(events)))
    }
}

impl ToolFixtureStreamDriver {
    fn pick(&self, req: &LlmRequest) -> LlmResponse {
        let req_id = req
            .metadata
            .request_id
            .as_deref()
            .expect("fixture request must set metadata.request_id");
        let n = req_id
            .rsplit('-')
            .next()
            .and_then(|raw| raw.parse::<usize>().ok())
            .filter(|&n| n >= 1 && n <= self.responses.len())
            .unwrap_or_else(|| panic!("unexpected fixture request_id: {req_id}"));
        self.responses[n - 1].clone()
    }
}

fn drain_channel(rx: &mut tokio::sync::mpsc::Receiver<ExecutionEvent>) -> Vec<ExecutionEvent> {
    let mut out = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        out.push(ev);
    }
    out
}

fn tool_response(calls: Vec<LlmToolCall>, input: u32, output: u32) -> LlmResponse {
    LlmResponse {
        message: LlmAssistantMessage {
            content: Vec::new(),
            tool_calls: calls,
        },
        usage: Some(LlmUsage {
            input_tokens: Some(input),
            output_tokens: Some(output),
            total_tokens: Some(input + output),
            source: Some(LlmUsageSource::ProviderReported),
            ..Default::default()
        }),
        finish_reason: Some(LlmFinishReason::ToolCalls),
        raw_provider_response: None,
    }
}

#[tokio::test]
async fn structured_json_decision_complete_with_channel_observer_cost_and_replay() {
    let server = MockServer::start().await;
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "action": { "type": "string" },
            "confidence": { "type": "number" },
            "reason": { "type": "string" }
        },
        "required": ["action", "confidence", "reason"],
        "additionalProperties": false
    });

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(serde_json::json!({
            "model": "gpt-4o-mini",
            "top_p": 0.25,
            "seed": 42,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "decision_v1",
                    "schema": schema.clone(),
                    "strict": true
                }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "{\"action\":\"proceed\",\"confidence\":0.95,\"reason\":\"verified\"}"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 20_000,
                "completion_tokens": 4_000,
                "total_tokens": 24_000,
                "prompt_tokens_details": { "cached_tokens": 5_000 },
                "completion_tokens_details": { "reasoning_tokens": 1_000 }
            }
        })))
        .mount(&server)
        .await;

    let openai_driver: Arc<dyn LlmDriver> =
        Arc::new(OpenAiCompatibleDriver::new(OpenAiCompatibleDriverConfig {
            provider_id: "openai".to_string(),
            base_url: format!("{}/v1", server.uri()),
            model: "gpt-4o-mini".to_string(),
            api_key: None,
            timeout_ms: 5_000,
            response_excerpt_chars: 256,
        }));

    let catalog = Arc::new(
        parse_model_catalog_json(include_str!(
            "../../../examples/catalog/openai_compatible.json"
        ))
        .unwrap(),
    );
    let cost_estimator = Arc::new(CatalogCostEstimator::new(catalog));
    let (channel_sink, mut rx) = BoundedChannelEventSink::new(64).unwrap();
    let channel_sink = Arc::new(channel_sink);
    let recorder = Arc::new(RecordingExecutionEventSink::default());
    let fanout = Arc::new(FanoutExecutionEventSink::new(vec![
        channel_sink.clone() as Arc<dyn ExecutionEventSink>,
        recorder.clone() as Arc<dyn ExecutionEventSink>,
    ]));
    let policy = ExecutionPolicyMetadata {
        policy_id: "decision-policy".to_string(),
        policy_version: "1.0.0".to_string(),
        decision_digest: Some("digest-v1".to_string()),
    };

    let driver = ReliableLlmDriverBuilder::new(SingleDriverFactory {
        driver: openai_driver,
    })
    .routes(vec![LlmRoute::new(
        "decision-route",
        "openai",
        "gpt-4o-mini",
    )])
    .policy(LlmFallbackPolicy {
        max_attempts_per_route: 1,
        ..Default::default()
    })
    .advisory_cost_estimator(cost_estimator)
    .execution_policy_metadata(policy.clone())
    .execution_observer(fanout)
    .build()
    .unwrap();

    let mut req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("decide safely".to_string())],
    }])
    .with_response_format(LlmResponseFormat::JsonSchema {
        name: "decision_v1".to_string(),
        schema,
        strict: true,
    })
    .with_top_p(0.25)
    .with_seed(42);
    req.metadata.execution_id = Some("exec-host-decision-1".to_string());
    req.metadata.parent_execution_id = Some("exec-root-0".to_string());
    req.metadata
        .tags
        .insert("eval_target".to_string(), "decision-primary".to_string());

    let response = driver.complete(req.clone()).await.unwrap();
    let usage = response.usage.as_ref().expect("usage present");
    assert_eq!(usage.source, Some(LlmUsageSource::ProviderReported));
    assert_eq!(usage.cached_input_tokens, Some(5_000));
    assert_eq!(usage.reasoning_tokens, Some(1_000));

    assert_eq!(server.received_requests().await.unwrap().len(), 1);
    assert_eq!(channel_sink.dropped_count(), 0);
    assert_eq!(recorder.dropped_count(), 0);
    let events = drain_channel(&mut rx);
    assert!(events.windows(2).all(|w| w[0].sequence < w[1].sequence));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::ExecutionStarted { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::RouteSelected { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::AttemptStarted { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::AttemptCompleted { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::ExecutionCompleted { .. }))
            .count(),
        1
    );
    let completed = events
        .iter()
        .find(|e| matches!(e.kind, ExecutionEventKind::ExecutionCompleted { .. }))
        .expect("completed event present");
    assert_eq!(completed.execution_id, "exec-host-decision-1");
    assert_eq!(
        completed.parent_execution_id.as_deref(),
        Some("exec-root-0")
    );
    assert_eq!(completed.policy.as_ref(), Some(&policy));
    let expected_cost_microunits = match &completed.kind {
        ExecutionEventKind::ExecutionCompleted {
            outcome,
            advisory_cost,
            ..
        } => {
            assert_eq!(*outcome, ExecutionOutcome::Succeeded);
            let cost = advisory_cost.as_ref().expect("advisory cost present");
            // examples/catalog/openai_compatible.json: (20_000 * 150 + 4_000 * 600) / 1_000_000 = 5
            assert_eq!(cost.total_cost_microunits, 5);
            cost.total_cost_microunits
        }
        _ => unreachable!(),
    };

    let mut properties = BTreeMap::new();
    properties.insert(
        "action".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::String,
            allowed_values: Some(vec![
                serde_json::json!("proceed"),
                serde_json::json!("defer"),
                serde_json::json!("reject"),
            ]),
        },
    );
    properties.insert(
        "confidence".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::Number,
            allowed_values: None,
        },
    );
    properties.insert(
        "reason".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::String,
            allowed_values: None,
        },
    );
    let case = EvalCase {
        case_id: "decision-1".to_string(),
        request: req,
        expected: EvalExpectation::JsonSchema {
            schema: JsonObjectSchema {
                required_keys: vec![
                    "action".to_string(),
                    "confidence".to_string(),
                    "reason".to_string(),
                ],
                properties,
                additional_properties: false,
            },
            strip_code_fence: false,
        },
        metadata: BTreeMap::new(),
    };
    let score = JsonSchemaScorer.score(&case, &response);
    assert!(score.passed, "{:?}", score.failure_reason);

    let jsonl = recorder.to_jsonl().unwrap();
    let score_record = CaseScoreRecord {
        execution_id: "exec-host-decision-1".to_string(),
        case_id: case.case_id,
        target_id: "decision-primary".to_string(),
        score,
    };
    let replay =
        ReplayAnalyzer::analyze_jsonl(&jsonl, &[score_record], ReplayGroupBy::TargetTag).unwrap();
    assert!(replay.warnings.is_empty(), "{:?}", replay.warnings);
    assert_eq!(replay.groups.len(), 1);
    let group = &replay.groups[0];
    assert_eq!(group.target_id, "decision-primary");
    assert!(!group.advisory_only);
    assert_eq!(group.passed_count, 1);
    assert_eq!(group.succeeded_count, 1);
    assert_eq!(group.total_input_tokens, 20_000);
    assert_eq!(group.total_output_tokens, 4_000);
    assert_eq!(group.total_cached_input_tokens, 5_000);
    assert_eq!(group.total_reasoning_tokens, 1_000);
    assert_eq!(
        group.total_advisory_cost_microunits,
        expected_cost_microunits
    );
}

#[tokio::test]
async fn streaming_tool_call_with_anthropic_cache_normalization_cancel_and_cost_route_comparison() {
    // Part A: Anthropic SSE wire + cache normalization + observer + ToolCallScorer
    let server = MockServer::start().await;
    let sse_body = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-sonnet-latest\",\"stop_reason\":null,\"usage\":{\"input_tokens\":4000,\"cache_read_input_tokens\":6000,\"cache_creation_input_tokens\":2000,\"output_tokens\":0}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read_file\",\"input\":{}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":2000}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body),
        )
        .mount(&server)
        .await;

    let anthropic_driver: Arc<dyn LlmDriver> =
        Arc::new(AnthropicDriver::new(AnthropicDriverConfig {
            provider_id: "anthropic".to_string(),
            base_url: server.uri(),
            model: "claude-3-5-sonnet-latest".to_string(),
            api_key: None,
            anthropic_version: "2023-06-01".to_string(),
            timeout_ms: 5_000,
            response_excerpt_chars: 256,
        }));
    let anthropic_catalog = Arc::new(
        parse_model_catalog_json(include_str!("../../../examples/catalog/anthropic.json")).unwrap(),
    );
    let anthropic_cost = Arc::new(CatalogCostEstimator::new(Arc::clone(&anthropic_catalog)));
    let (channel_sink, mut rx) = BoundedChannelEventSink::new(64).unwrap();
    let channel_sink = Arc::new(channel_sink);

    let driver = ReliableLlmDriverBuilder::new(SingleDriverFactory {
        driver: anthropic_driver,
    })
    .routes(vec![LlmRoute::new(
        "anthropic-route",
        "anthropic",
        "claude-3-5-sonnet-latest",
    )])
    .policy(LlmFallbackPolicy {
        max_attempts_per_route: 1,
        ..Default::default()
    })
    .advisory_cost_estimator(anthropic_cost)
    .execution_observer(channel_sink.clone() as Arc<dyn ExecutionEventSink>)
    .build()
    .unwrap();

    let mut req_a = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("inspect Cargo.toml".to_string())],
    }])
    .with_max_tokens(512);
    req_a.metadata.execution_id = Some("exec-anth-stream-ok".to_string());

    let mut stream = driver.stream(req_a.clone());
    let mut tool_order: Vec<String> = Vec::new();
    let mut tool_names: BTreeMap<String, String> = BTreeMap::new();
    let mut tool_args: BTreeMap<String, String> = BTreeMap::new();
    let mut final_usage: Option<LlmUsage> = None;
    let mut finish_reason: Option<LlmFinishReason> = None;

    while let Some(item) = stream.next().await {
        match item.unwrap() {
            LlmStreamEvent::ToolCallStart { id, name } => {
                tool_order.push(id.clone());
                tool_names.insert(id.clone(), name);
                tool_args.insert(id, String::new());
            }
            LlmStreamEvent::ToolCallArgumentsDelta { id, delta } => {
                tool_args.get_mut(&id).unwrap().push_str(&delta);
            }
            LlmStreamEvent::Usage(u) => final_usage = Some(u),
            LlmStreamEvent::MessageEnd { finish_reason: fr } => finish_reason = fr,
            _ => {}
        }
    }
    drop(stream);

    let usage = final_usage.expect("merged usage emitted");
    assert_eq!(usage.input_tokens, Some(12_000));
    assert_eq!(usage.cached_input_tokens, Some(6_000));
    assert_eq!(usage.cache_creation_input_tokens, Some(2_000));
    assert_eq!(usage.output_tokens, Some(2_000));
    assert_eq!(usage.total_tokens, Some(14_000));
    assert_eq!(usage.source, Some(LlmUsageSource::ProviderReported));

    assert_eq!(channel_sink.dropped_count(), 0);
    let events_a = drain_channel(&mut rx);
    assert!(events_a.windows(2).all(|w| w[0].sequence < w[1].sequence));
    assert_eq!(
        events_a
            .iter()
            .filter(|e| matches!(
                e.kind,
                ExecutionEventKind::ExecutionStarted {
                    streaming: true,
                    ..
                }
            ))
            .count(),
        1
    );
    assert_eq!(
        events_a
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::RouteSelected { .. }))
            .count(),
        1
    );
    assert_eq!(
        events_a
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::AttemptStarted { .. }))
            .count(),
        1
    );
    assert_eq!(
        events_a
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::FirstToken { .. }))
            .count(),
        1
    );
    assert_eq!(
        events_a
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::AttemptCompleted { .. }))
            .count(),
        1
    );
    assert_eq!(
        events_a
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::ExecutionCompleted { .. }))
            .count(),
        1
    );
    let completed_a = events_a
        .iter()
        .find(|e| matches!(e.kind, ExecutionEventKind::ExecutionCompleted { .. }))
        .expect("completed event present");
    match &completed_a.kind {
        ExecutionEventKind::ExecutionCompleted {
            outcome,
            finish_reason: fr,
            usage: completed_usage,
            advisory_cost,
            ..
        } => {
            assert_eq!(*outcome, ExecutionOutcome::Succeeded);
            assert_eq!(*fr, Some(LlmFinishReason::ToolCalls));
            assert_eq!(completed_usage.as_ref(), Some(&usage));
            // examples/catalog/anthropic.json: (12_000 * 300 + 2_000 * 1_500) / 1_000_000 = 6
            assert_eq!(advisory_cost.as_ref().unwrap().total_cost_microunits, 6);
        }
        _ => unreachable!(),
    }

    // Verify granular cache-token pricing end-to-end on the normalized Anthropic usage.
    // non-cached=4_000 @1000/1M = 4, cache_read=6_000 @100/1M = 0 (truncated),
    // cache_creation=2_000 @1500/1M = 3, output=2_000 @5000/1M = 10 -> total=17.
    let granular_catalog = Arc::new(
        parse_model_catalog_json(
            r#"{
                "providers": [{
                    "provider_id": "anthropic",
                    "display_name": "Anthropic",
                    "provider_kind": "anthropic",
                    "source": { "name": "test", "effective_date": "2026-12-31" },
                    "models": [{
                        "provider_id": "anthropic",
                        "model_id": "claude-3-5-sonnet-latest",
                        "display_name": "Claude 3.5 Sonnet",
                        "context_window_tokens": 200000,
                        "max_output_tokens": 8192,
                        "input_modalities": ["text"],
                        "output_modalities": ["text"],
                        "capabilities": { "supports_tools": true, "supports_streaming": true, "supports_prompt_caching": true },
                        "cost": {
                            "input_token_price": { "amount_microunits": 1000, "currency": "USD", "unit": "per_million_tokens" },
                            "cached_input_token_price": { "amount_microunits": 100, "currency": "USD", "unit": "per_million_tokens" },
                            "cache_creation_input_token_price": { "amount_microunits": 1500, "currency": "USD", "unit": "per_million_tokens" },
                            "output_token_price": { "amount_microunits": 5000, "currency": "USD", "unit": "per_million_tokens" },
                            "effective_date": "2026-12-31",
                            "source": { "name": "test", "effective_date": "2026-12-31" }
                        },
                        "source": { "name": "test", "effective_date": "2026-12-31" }
                    }]
                }]
            }"#,
        )
        .unwrap(),
    );
    let granular_cost = taiyi_llm_observe::AdvisoryCostEstimator::estimate(
        &CatalogCostEstimator::new(granular_catalog),
        "anthropic",
        "claude-3-5-sonnet-latest",
        &usage,
    )
    .expect("granular cost summary");
    assert_eq!(granular_cost.input_cost_microunits, 4);
    assert_eq!(granular_cost.cached_input_cost_microunits, 0);
    assert_eq!(granular_cost.cache_creation_input_cost_microunits, 3);
    assert_eq!(granular_cost.output_cost_microunits, 10);
    assert_eq!(granular_cost.total_cost_microunits, 17);

    let tool_calls = tool_order
        .into_iter()
        .map(|id| LlmToolCall {
            name: tool_names.remove(&id).unwrap(),
            arguments_json: serde_json::from_str(&tool_args.remove(&id).unwrap()).unwrap(),
            id,
        })
        .collect();
    let reassembled = LlmResponse {
        message: LlmAssistantMessage {
            content: Vec::new(),
            tool_calls,
        },
        usage: Some(usage),
        finish_reason,
        raw_provider_response: None,
    };
    let mut exact_args = BTreeMap::new();
    exact_args.insert("path".to_string(), serde_json::json!("Cargo.toml"));
    let tc_case = EvalCase {
        case_id: "tc-anth".to_string(),
        request: req_a,
        expected: EvalExpectation::ToolCall {
            min_calls: 1,
            max_calls: Some(1),
            required_calls: vec![ToolCallExpectation {
                name: "read_file".to_string(),
                required_args: vec!["path".to_string()],
                exact_args,
                arg_types: BTreeMap::new(),
            }],
            forbidden_tools: Vec::new(),
            ordered: false,
        },
        metadata: BTreeMap::new(),
    };
    assert!(ToolCallScorer.score(&tc_case, &reassembled).passed);

    // Part B: Mid-stream drop cancellation 1:1 terminal invariant
    let mut req_b = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("cancel early".to_string())],
    }])
    .with_max_tokens(512);
    req_b.metadata.execution_id = Some("exec-anth-stream-cancel".to_string());

    let mut cancel_stream = driver.stream(req_b);
    let first = cancel_stream.next().await;
    assert!(matches!(first, Some(Ok(LlmStreamEvent::MessageStart))));
    drop(cancel_stream);

    let events_b: Vec<ExecutionEvent> = drain_channel(&mut rx)
        .into_iter()
        .filter(|e| e.execution_id == "exec-anth-stream-cancel")
        .collect();
    assert_eq!(
        events_b
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::AttemptCompleted { .. }))
            .count(),
        0
    );
    assert_eq!(
        events_b
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::FirstToken { .. }))
            .count(),
        0
    );
    let started_seq = events_b
        .iter()
        .find(|e| matches!(e.kind, ExecutionEventKind::ExecutionStarted { .. }))
        .map(|e| e.sequence)
        .expect("ExecutionStarted present");
    let cancelled_seq = events_b
        .iter()
        .find(|e| matches!(e.kind, ExecutionEventKind::AttemptCancelled { .. }))
        .map(|e| e.sequence)
        .expect("AttemptCancelled present");
    let completed_seq = events_b
        .iter()
        .find(|e| {
            matches!(
                e.kind,
                ExecutionEventKind::ExecutionCompleted {
                    outcome: ExecutionOutcome::Cancelled,
                    ..
                }
            )
        })
        .map(|e| e.sequence)
        .expect("ExecutionCompleted(Cancelled) present");
    assert!(started_seq < cancelled_seq && cancelled_seq < completed_seq);
    assert_eq!(
        events_b
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::ExecutionStarted { .. }))
            .count(),
        1
    );
    assert_eq!(
        events_b
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::AttemptCancelled { .. }))
            .count(),
        1
    );
    assert_eq!(
        events_b
            .iter()
            .filter(|e| matches!(e.kind, ExecutionEventKind::ExecutionCompleted { .. }))
            .count(),
        1
    );

    // Part C: Static cost route selection + EvalRunner Stream mode comparison + Replay parity
    let openai_catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    let mut merged_providers = openai_catalog.providers;
    merged_providers.extend(anthropic_catalog.providers.clone());
    let merged_catalog = Arc::new(ModelCatalog {
        providers: merged_providers,
    });
    let selected = select_catalog_routes(
        &merged_catalog,
        RouteSelectionRequest {
            routes: vec![
                LlmRoute::new("anth", "anthropic", "claude-3-5-sonnet-latest"),
                LlmRoute::new("oai", "openai", "gpt-4o-mini"),
            ],
            requirement: CapabilityRequirement {
                needs_tools: true,
                needs_streaming: true,
                ..Default::default()
            },
            usage: Some(LlmUsage {
                input_tokens: Some(10_000),
                output_tokens: Some(2_000),
                total_tokens: Some(12_000),
                ..Default::default()
            }),
            order_by_estimated_cost: true,
        },
    )
    .unwrap();
    assert_eq!(selected.supported.len(), 2);
    assert_eq!(selected.supported[0].route.provider_id, "openai");
    assert_eq!(selected.supported[0].route.model, "gpt-4o-mini");

    let dataset =
        parse_dataset_json(include_str!("../fixtures/zen_agent_tool_call_v1.json")).unwrap();
    let merged_cost = Arc::new(CatalogCostEstimator::new(merged_catalog));
    let shared_responses = vec![
        tool_response(
            vec![LlmToolCall {
                id: "t1".to_string(),
                name: "read_file".to_string(),
                arguments_json: serde_json::json!({ "path": "Cargo.toml" }),
            }],
            10_000,
            2_000,
        ),
        tool_response(
            vec![
                LlmToolCall {
                    id: "t2a".to_string(),
                    name: "read_file".to_string(),
                    arguments_json: serde_json::json!({ "path": "Cargo.toml" }),
                },
                LlmToolCall {
                    id: "t2b".to_string(),
                    name: "search_text".to_string(),
                    arguments_json: serde_json::json!({ "query": "EvalRunner" }),
                },
            ],
            10_000,
            2_000,
        ),
        tool_response(
            vec![
                LlmToolCall {
                    id: "t3a".to_string(),
                    name: "read_file".to_string(),
                    arguments_json: serde_json::json!({ "path": "README.md" }),
                },
                LlmToolCall {
                    id: "t3b".to_string(),
                    name: "edit_file".to_string(),
                    arguments_json: serde_json::json!({ "path": "README.md", "line": 12 }),
                },
            ],
            10_000,
            2_000,
        ),
        LlmResponse {
            message: LlmAssistantMessage {
                content: vec![LlmContentBlock::Text("4".to_string())],
                tool_calls: Vec::new(),
            },
            usage: Some(LlmUsage {
                input_tokens: Some(10_000),
                output_tokens: Some(2_000),
                total_tokens: Some(12_000),
                source: Some(LlmUsageSource::ProviderReported),
                ..Default::default()
            }),
            finish_reason: Some(LlmFinishReason::Stop),
            raw_provider_response: None,
        },
    ];
    let fixture_driver: Arc<dyn LlmDriver> = Arc::new(ToolFixtureStreamDriver {
        responses: shared_responses,
    });
    let output = EvalRunner::run(
        &dataset,
        vec![
            EvalTarget::new(
                "primary-anthropic",
                "anthropic",
                "claude-3-5-sonnet-latest",
                Arc::clone(&fixture_driver),
            )
            .with_cost_estimator(merged_cost.clone()),
            EvalTarget::new(
                "cheapest-openai",
                selected.supported[0].route.provider_id.clone(),
                selected.supported[0].route.model.clone(),
                fixture_driver,
            )
            .with_cost_estimator(merged_cost),
        ],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig {
            mode: EvalExecutionMode::Stream,
            max_concurrency: 2,
            max_cases: None,
            max_advisory_cost_microunits: None,
        },
    )
    .await
    .unwrap();

    let primary_rep = &output.comparison.targets[0];
    let cheapest_rep = &output.comparison.targets[1];
    assert_eq!(primary_rep.passed_count, 4);
    assert_eq!(cheapest_rep.passed_count, 4);
    assert!(
        cheapest_rep.total_advisory_cost_microunits < primary_rep.total_advisory_cost_microunits
    );

    let json_report = output.comparison.to_json_pretty().unwrap();
    let parsed_json: serde_json::Value = serde_json::from_str(&json_report).unwrap();
    assert_eq!(parsed_json["targets"].as_array().unwrap().len(), 2);
    assert_eq!(parsed_json["targets"][0]["target_id"], "primary-anthropic");
    assert_eq!(parsed_json["targets"][1]["target_id"], "cheapest-openai");
    let md_report = output.comparison.to_markdown();
    assert!(md_report.contains("primary-anthropic"));
    assert!(md_report.contains("cheapest-openai"));

    let archive = RecordingExecutionEventSink::default();
    for event in &output.events {
        archive.emit(event.clone()).unwrap();
    }
    let replayed = ReplayAnalyzer::analyze_jsonl(
        &archive.to_jsonl().unwrap(),
        &output.scores,
        ReplayGroupBy::TargetTag,
    )
    .unwrap();
    assert!(replayed.warnings.is_empty(), "{:?}", replayed.warnings);
    for target_rep in &output.comparison.targets {
        let matched = replayed
            .groups
            .iter()
            .find(|g| g.target_id == target_rep.target_id)
            .expect("target present in replay");
        assert_eq!(matched, target_rep);
    }
}
