use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use futures_util::StreamExt;
use serde_json::json;
use taiyi_llm_adapters::{
    GeminiDriver, GeminiDriverConfig, OpenAiResponsesDriver, OpenAiResponsesDriverConfig,
};
use taiyi_llm_catalog::{parse_model_catalog_json, CatalogCostEstimator};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmResponseFormat, LlmStreamEvent,
};
use taiyi_llm_eval::{
    CaseScoreRecord, EvalCase, EvalDataset, EvalExecutionMode, EvalExpectation, EvalRunConfig,
    EvalRunner, EvalScorer, EvalTarget, ExpectationDispatchScorer, JsonFieldSpec, JsonFieldType,
    JsonObjectSchema, JsonSchemaScorer, ReplayAnalyzer, ReplayGroupBy, TaskClass,
    ToolCallExpectation, ToolCallScorer,
};
use taiyi_llm_observe::{
    encode_events_jsonl, BoundedChannelEventSink, ExecutionEvent, ExecutionEventKind,
    ExecutionOutcome, ExecutionPolicyMetadata, RecordingExecutionEventSink,
};
use taiyi_llm_reliable::{LlmDriverFactory, LlmFallbackPolicy, LlmRoute, ReliableLlmDriverBuilder};
use wiremock::{
    matchers::{header, method, path, query_param, query_param_is_missing},
    Mock, MockServer, Request, Respond, ResponseTemplate,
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

fn drain_channel(rx: &mut tokio::sync::mpsc::Receiver<ExecutionEvent>) -> Vec<ExecutionEvent> {
    let mut out = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        out.push(ev);
    }
    out
}

fn decision_schema() -> JsonObjectSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "decision".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::String,
            allowed_values: Some(vec![json!("allow"), json!("deny")]),
        },
    );
    JsonObjectSchema {
        required_keys: vec!["decision".to_string()],
        properties,
        additional_properties: false,
    }
}

fn assemble_stream_tool_response(stream_events: &[LlmStreamEvent]) -> taiyi_llm_core::LlmResponse {
    let mut call_name = String::new();
    let mut call_args = String::new();
    let mut call_id = String::new();
    for ev in stream_events {
        match ev {
            LlmStreamEvent::ToolCallStart { id, name } => {
                call_id = id.clone();
                call_name = name.clone();
            }
            LlmStreamEvent::ToolCallArgumentsDelta { delta, .. } => call_args.push_str(delta),
            _ => {}
        }
    }
    taiyi_llm_core::LlmResponse {
        message: taiyi_llm_core::LlmAssistantMessage {
            content: Vec::new(),
            tool_calls: vec![taiyi_llm_core::LlmToolCall {
                id: call_id,
                name: call_name,
                arguments_json: serde_json::from_str(&call_args).unwrap(),
            }],
        },
        usage: None,
        finish_reason: Some(LlmFinishReason::ToolCalls),
        raw_provider_response: None,
    }
}

#[tokio::test]
async fn openai_responses_complete_stream_tool_cancel_cost_and_replay_e2e() {
    let server = MockServer::start().await;
    let catalog = Arc::new(
        parse_model_catalog_json(include_str!(
            "../../../examples/catalog/openai_responses.json"
        ))
        .unwrap(),
    );
    let cost_estimator = Arc::new(CatalogCostEstimator::new(catalog));

    // 1. Non-streaming JsonSchema decision with cached + reasoning tokens
    Mock::given(method("POST"))
        .and(path("/complete/responses"))
        .and(header("authorization", "Bearer sk-responses-e2e-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp_e2e_1",
            "status": "completed",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{ "type": "summary_text", "text": "Policy permits action." }]
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "{\"decision\":\"allow\"}" }]
                }
            ],
            "usage": {
                "input_tokens": 2_000_000,
                "output_tokens": 2_000_000,
                "total_tokens": 4_000_000,
                "input_tokens_details": { "cached_tokens": 1_000_000 },
                "output_tokens_details": { "reasoning_tokens": 1_000_000 }
            }
        })))
        .expect(1)
        .mount(&server)
        .await;

    let (sink, mut rx) = BoundedChannelEventSink::new(64).unwrap();
    let sink = Arc::new(sink);

    let raw_complete: Arc<dyn LlmDriver> =
        Arc::new(OpenAiResponsesDriver::new(OpenAiResponsesDriverConfig {
            provider_id: "openai-responses".into(),
            base_url: format!("{}/complete", server.uri()),
            model: "gpt-5".into(),
            api_key: Some("sk-responses-e2e-secret".into()),
            timeout_ms: 5_000,
            response_excerpt_chars: 256,
        }));

    let reliable = ReliableLlmDriverBuilder::new(SingleDriverFactory {
        driver: raw_complete,
    })
    .routes(vec![LlmRoute::new(
        "responses-primary",
        "openai-responses",
        "gpt-5",
    )])
    .execution_observer(sink.clone())
    .advisory_cost_estimator(cost_estimator)
    .execution_policy_metadata(ExecutionPolicyMetadata {
        policy_id: "e2e-native".into(),
        policy_version: "1".into(),
        decision_digest: None,
    })
    .build()
    .unwrap();

    let mut req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("Approve?".into())],
    }])
    .with_response_format(LlmResponseFormat::JsonSchema {
        name: "decision_v1".into(),
        schema: json!({
            "type": "object",
            "properties": { "decision": { "type": "string" } },
            "required": ["decision"],
            "additionalProperties": false
        }),
        strict: true,
    });
    req.metadata.execution_id = Some("exec-responses-e2e-1".into());

    let resp = reliable.complete(req).await.expect("complete must succeed");
    assert_eq!(resp.finish_reason, Some(LlmFinishReason::Stop));
    assert!(resp
        .message
        .content
        .contains(&LlmContentBlock::Thinking("Policy permits action.".into())));

    let case = EvalCase {
        case_id: "resp-c1".into(),
        request: LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("Approve?".into())],
        }]),
        expected: EvalExpectation::JsonSchema {
            schema: decision_schema(),
            strip_code_fence: false,
        },
        metadata: BTreeMap::new(),
    };
    let score = JsonSchemaScorer.score(&case, &resp);
    assert!(score.passed, "score: {score:?}");

    let events = drain_channel(&mut rx);
    assert_eq!(sink.dropped_count(), 0);
    let jsonl = encode_events_jsonl(&events).unwrap();
    assert!(!jsonl.contains("sk-responses-e2e-secret"));

    let score_record = CaseScoreRecord {
        execution_id: "exec-responses-e2e-1".into(),
        case_id: "resp-c1".into(),
        target_id: "responses-primary".into(),
        score,
    };
    let summary =
        ReplayAnalyzer::analyze_jsonl(&jsonl, &[score_record], ReplayGroupBy::RouteId).unwrap();
    assert!(summary.warnings.is_empty(), "{:?}", summary.warnings);
    assert_eq!(summary.groups.len(), 1);
    let group = &summary.groups[0];
    assert_eq!(group.sample_size, 1);
    assert_eq!(group.succeeded_count, 1);
    assert_eq!(group.passed_count, 1);
    // 1M non-cached (1250) + 1M cached (125) + 1M non-reasoning output (10000) + 1M reasoning (10000) = 21375
    assert_eq!(group.total_advisory_cost_microunits, 21_375);

    // 2. Streaming tool call through ReliableLlmDriver + ToolCallScorer
    let tool_sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_tool_1\"}}\n\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_resp_1\",\"name\":\"lookup\"}}\n\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}\n\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"output_index\":0,\"arguments\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
    );
    Mock::given(method("POST"))
        .and(path("/tool_stream/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(tool_sse, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;

    let raw_tool_stream: Arc<dyn LlmDriver> =
        Arc::new(OpenAiResponsesDriver::new(OpenAiResponsesDriverConfig {
            provider_id: "openai-responses".into(),
            base_url: format!("{}/tool_stream", server.uri()),
            model: "gpt-5".into(),
            api_key: None,
            timeout_ms: 5_000,
            response_excerpt_chars: 256,
        }));
    let reliable_tool_stream = ReliableLlmDriverBuilder::new(SingleDriverFactory {
        driver: raw_tool_stream,
    })
    .routes(vec![LlmRoute::new(
        "responses-tool-stream",
        "openai-responses",
        "gpt-5",
    )])
    .build()
    .unwrap();

    let tool_stream_events: Vec<_> = reliable_tool_stream
        .stream(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("weather".into())],
        }]))
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let assembled = assemble_stream_tool_response(&tool_stream_events);
    let tool_case = EvalCase {
        case_id: "resp-tool-1".into(),
        request: LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("weather".into())],
        }]),
        expected: EvalExpectation::ToolCall {
            min_calls: 1,
            max_calls: Some(1),
            required_calls: vec![ToolCallExpectation {
                name: "lookup".into(),
                required_args: vec!["city".into()],
                exact_args: BTreeMap::from([("city".into(), json!("Tokyo"))]),
                arg_types: BTreeMap::new(),
            }],
            forbidden_tools: Vec::new(),
            ordered: false,
        },
        metadata: BTreeMap::new(),
    };
    let tool_score = ToolCallScorer.score(&tool_case, &assembled);
    assert!(tool_score.passed, "tool score: {tool_score:?}");

    // 3. Streaming mid-stream drop cancellation emits strict 1:1 ExecutionStarted / ExecutionCompleted(Cancelled)
    let sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_s1\"}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"chunk-1\"}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"chunk-2\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
    );
    Mock::given(method("POST"))
        .and(path("/stream/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;

    let (cancel_sink, mut cancel_rx) = BoundedChannelEventSink::new(64).unwrap();
    let cancel_sink = Arc::new(cancel_sink);
    let raw_stream: Arc<dyn LlmDriver> =
        Arc::new(OpenAiResponsesDriver::new(OpenAiResponsesDriverConfig {
            provider_id: "openai-responses".into(),
            base_url: format!("{}/stream", server.uri()),
            model: "gpt-5".into(),
            api_key: None,
            timeout_ms: 5_000,
            response_excerpt_chars: 256,
        }));
    let reliable_stream = ReliableLlmDriverBuilder::new(SingleDriverFactory { driver: raw_stream })
        .routes(vec![LlmRoute::new(
            "responses-stream",
            "openai-responses",
            "gpt-5",
        )])
        .execution_observer(cancel_sink.clone())
        .build()
        .unwrap();

    {
        let mut s = reliable_stream.stream(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("stream".into())],
        }]));
        let first = s.next().await.unwrap().unwrap();
        assert_eq!(first, LlmStreamEvent::MessageStart);
        let second = s.next().await.unwrap().unwrap();
        assert_eq!(second, LlmStreamEvent::TextDelta("chunk-1".into()));
    }

    assert_eq!(cancel_sink.dropped_count(), 0);
    let cancel_events = drain_channel(&mut cancel_rx);
    let started = cancel_events
        .iter()
        .filter(|e| matches!(e.kind, ExecutionEventKind::ExecutionStarted { .. }))
        .count();
    let cancelled_attempts = cancel_events
        .iter()
        .filter(|e| matches!(e.kind, ExecutionEventKind::AttemptCancelled { .. }))
        .count();
    let completed_cancelled = cancel_events
        .iter()
        .filter(|e| {
            matches!(
                e.kind,
                ExecutionEventKind::ExecutionCompleted {
                    outcome: ExecutionOutcome::Cancelled,
                    ..
                }
            )
        })
        .count();
    assert_eq!(started, 1);
    assert_eq!(cancelled_attempts, 1);
    assert_eq!(completed_cancelled, 1);

    let cancel_replay = ReplayAnalyzer::analyze_events(&cancel_events, &[], ReplayGroupBy::RouteId);
    assert!(
        cancel_replay.warnings.is_empty(),
        "{:?}",
        cancel_replay.warnings
    );
    assert_eq!(cancel_replay.groups.len(), 1);
    assert_eq!(cancel_replay.groups[0].cancelled_count, 1);
}

struct RetryOnceResponder {
    hits: Arc<AtomicUsize>,
}

impl Respond for RetryOnceResponder {
    fn respond(&self, _request: &Request) -> ResponseTemplate {
        if self.hits.fetch_add(1, Ordering::SeqCst) == 0 {
            ResponseTemplate::new(429)
                .insert_header("retry-after", "0")
                .set_body_json(json!({
                    "error": {
                        "code": 429,
                        "message": "Rate limit hit for AIzaSyLeakedRetrySecret",
                        "status": "RESOURCE_EXHAUSTED"
                    }
                }))
        } else {
            ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            { "text": "Checked rules.", "thought": true },
                            { "text": "{\"decision\":\"allow\"}" }
                        ]
                    },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 2_000_000,
                    "cachedContentTokenCount": 1_000_000,
                    "candidatesTokenCount": 1_000_000,
                    "thoughtsTokenCount": 1_000_000,
                    "totalTokenCount": 4_000_000
                }
            }))
        }
    }
}

#[tokio::test]
async fn gemini_retry_complete_stream_thinking_cost_redaction_and_replay_e2e() {
    let server = MockServer::start().await;
    let catalog = Arc::new(
        parse_model_catalog_json(include_str!("../../../examples/catalog/gemini.json")).unwrap(),
    );
    let cost_estimator = Arc::new(CatalogCostEstimator::new(catalog));

    let hits = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-pro:generateContent"))
        .and(header("x-goog-api-key", "AIzaSyGeminiE2ESecret"))
        .and(query_param_is_missing("key"))
        .respond_with(RetryOnceResponder {
            hits: Arc::clone(&hits),
        })
        .expect(2)
        .mount(&server)
        .await;

    let recorder = Arc::new(RecordingExecutionEventSink::default());
    let raw_gemini: Arc<dyn LlmDriver> = Arc::new(GeminiDriver::new(GeminiDriverConfig {
        provider_id: "gemini".into(),
        base_url: server.uri(),
        model: "gemini-2.5-pro".into(),
        api_key: Some("AIzaSyGeminiE2ESecret".into()),
        timeout_ms: 5_000,
        response_excerpt_chars: 256,
    }));

    let reliable = ReliableLlmDriverBuilder::new(SingleDriverFactory { driver: raw_gemini })
        .routes(vec![LlmRoute::new(
            "gemini-primary",
            "gemini",
            "gemini-2.5-pro",
        )])
        .policy(LlmFallbackPolicy {
            max_attempts_per_route: 2,
            base_backoff_ms: 1,
            max_backoff_ms: 10,
            ..Default::default()
        })
        .execution_observer(recorder.clone())
        .advisory_cost_estimator(cost_estimator)
        .build()
        .unwrap();

    let mut req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("Decide".into())],
    }]);
    req.metadata.execution_id = Some("exec-gemini-e2e-1".into());

    let resp = reliable
        .complete(req)
        .await
        .expect("retry should succeed on second attempt");

    assert_eq!(hits.load(Ordering::SeqCst), 2);
    assert_eq!(resp.finish_reason, Some(LlmFinishReason::Stop));
    assert!(resp
        .message
        .content
        .contains(&LlmContentBlock::Thinking("Checked rules.".into())));

    let decision_case = EvalCase {
        case_id: "gem-c1".into(),
        request: LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("Decide".into())],
        }]),
        expected: EvalExpectation::JsonSchema {
            schema: decision_schema(),
            strip_code_fence: false,
        },
        metadata: BTreeMap::new(),
    };
    let decision_score = JsonSchemaScorer.score(&decision_case, &resp);
    assert!(decision_score.passed, "score: {decision_score:?}");

    let events = recorder.events();
    assert!(
        events.iter().any(|e| matches!(
            e.kind,
            ExecutionEventKind::AttemptFailed {
                failure_kind: LlmFailureKind::RateLimited { .. },
                ..
            }
        )),
        "expected RateLimited AttemptFailed event from first 429"
    );
    let jsonl = encode_events_jsonl(&events).unwrap();
    assert!(!jsonl.contains("AIzaSyGeminiE2ESecret"));
    assert!(!jsonl.contains("AIzaSyLeakedRetrySecret"));

    let score_record = CaseScoreRecord {
        execution_id: "exec-gemini-e2e-1".into(),
        case_id: "gem-c1".into(),
        target_id: "gemini/gemini-2.5-pro".into(),
        score: decision_score,
    };
    let summary =
        ReplayAnalyzer::analyze_jsonl(&jsonl, &[score_record], ReplayGroupBy::ProviderModel)
            .unwrap();
    assert!(summary.warnings.is_empty(), "{:?}", summary.warnings);
    assert_eq!(summary.groups.len(), 1);
    let group = &summary.groups[0];
    assert_eq!(group.sample_size, 1);
    assert_eq!(group.succeeded_count, 1);
    assert_eq!(group.passed_count, 1);
    // Normalized: 1M non-cached (1250) + 1M cached (310) + 1M non-reasoning output (10000) + 1M reasoning (10000) = 21560
    assert_eq!(group.total_advisory_cost_microunits, 21_560);

    // Streaming tool call triplet through ReliableLlmDriver + ToolCallScorer
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-pro:streamGenerateContent"))
        .and(query_param("alt", "sse"))
        .and(query_param_is_missing("key"))
        .and(header("x-goog-api-key", "AIzaSyGeminiE2ESecret"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"lookup\",\"args\":{\"city\":\"Tokyo\"}}}]},\"finishReason\":\"STOP\"}]}\n\n",
            "text/event-stream",
        ))
        .expect(1)
        .mount(&server)
        .await;

    let stream_events: Vec<_> = reliable
        .stream(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("weather".into())],
        }]))
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert!(matches!(
        stream_events.last(),
        Some(LlmStreamEvent::MessageEnd {
            finish_reason: Some(LlmFinishReason::ToolCalls)
        })
    ));

    let assembled = assemble_stream_tool_response(&stream_events);
    let tool_case = EvalCase {
        case_id: "gem-tool-1".into(),
        request: LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("weather".into())],
        }]),
        expected: EvalExpectation::ToolCall {
            min_calls: 1,
            max_calls: Some(1),
            required_calls: vec![ToolCallExpectation {
                name: "lookup".into(),
                required_args: vec!["city".into()],
                exact_args: BTreeMap::from([("city".into(), json!("Tokyo"))]),
                arg_types: BTreeMap::new(),
            }],
            forbidden_tools: Vec::new(),
            ordered: false,
        },
        metadata: BTreeMap::new(),
    };
    let tool_score = ToolCallScorer.score(&tool_case, &assembled);
    assert!(tool_score.passed, "tool score: {tool_score:?}");
}

#[tokio::test]
async fn eval_runner_compares_openai_responses_and_gemini_on_shared_dataset_complete_and_stream() {
    let server = MockServer::start().await;

    let mut merged_catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_responses.json"
    ))
    .unwrap();
    merged_catalog.providers.extend(
        parse_model_catalog_json(include_str!("../../../examples/catalog/gemini.json"))
            .unwrap()
            .providers,
    );
    let cost_estimator = Arc::new(CatalogCostEstimator::new(Arc::new(merged_catalog)));

    // Complete mocks
    Mock::given(method("POST"))
        .and(path("/complete/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{ "type": "output_text", "text": "{\"decision\":\"allow\"}" }]
            }],
            "usage": {
                "input_tokens": 2_000_000,
                "output_tokens": 2_000_000,
                "total_tokens": 4_000_000,
                "input_tokens_details": { "cached_tokens": 1_000_000 },
                "output_tokens_details": { "reasoning_tokens": 1_000_000 }
            }
        })))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/complete/models/gemini-2.5-pro:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "parts": [{ "text": "{\"decision\":\"allow\"}" }]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 2_000_000,
                "cachedContentTokenCount": 1_000_000,
                "candidatesTokenCount": 1_000_000,
                "thoughtsTokenCount": 1_000_000,
                "totalTokenCount": 4_000_000
            }
        })))
        .expect(1)
        .mount(&server)
        .await;

    // Stream mocks
    Mock::given(method("POST"))
        .and(path("/stream/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            concat!(
                "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r_s\"}}\n\n",
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"{\\\"decision\\\":\\\"allow\\\"}\"}\n\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":2000000,\"output_tokens\":2000000,\"total_tokens\":4000000,\"input_tokens_details\":{\"cached_tokens\":1000000},\"output_tokens_details\":{\"reasoning_tokens\":1000000}}}}\n\n",
            ),
            "text/event-stream",
        ))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/stream/models/gemini-2.5-pro:streamGenerateContent"))
        .and(query_param("alt", "sse"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            concat!(
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"{\\\"decision\\\":\\\"allow\\\"}\"}]},\"finishReason\":\"STOP\"}]}\n\n",
                "data: {\"usageMetadata\":{\"promptTokenCount\":2000000,\"cachedContentTokenCount\":1000000,\"candidatesTokenCount\":1000000,\"thoughtsTokenCount\":1000000,\"totalTokenCount\":4000000}}\n\n",
            ),
            "text/event-stream",
        ))
        .expect(1)
        .mount(&server)
        .await;

    let dataset = EvalDataset {
        schema_version: 1,
        dataset_id: "native-adapters-compare".into(),
        dataset_version: "1.0.0".into(),
        split: "test".into(),
        task_class: TaskClass::JsonDecision,
        cases: vec![EvalCase {
            case_id: "case-1".into(),
            request: LlmRequest::new(vec![LlmMessage::User {
                content: vec![LlmContentBlock::Text("Approve?".into())],
            }]),
            expected: EvalExpectation::JsonSchema {
                schema: decision_schema(),
                strip_code_fence: false,
            },
            metadata: BTreeMap::new(),
        }],
    };

    for (prefix, mode) in [
        ("complete", EvalExecutionMode::Complete),
        ("stream", EvalExecutionMode::Stream),
    ] {
        let responses_driver: Arc<dyn LlmDriver> =
            Arc::new(OpenAiResponsesDriver::new(OpenAiResponsesDriverConfig {
                provider_id: "openai-responses".into(),
                base_url: format!("{}/{prefix}", server.uri()),
                model: "gpt-5".into(),
                api_key: None,
                timeout_ms: 5_000,
                response_excerpt_chars: 256,
            }));
        let gemini_driver: Arc<dyn LlmDriver> = Arc::new(GeminiDriver::new(GeminiDriverConfig {
            provider_id: "gemini".into(),
            base_url: format!("{}/{prefix}", server.uri()),
            model: "gemini-2.5-pro".into(),
            api_key: None,
            timeout_ms: 5_000,
            response_excerpt_chars: 256,
        }));

        let output = EvalRunner::run(
            &dataset,
            vec![
                EvalTarget::new(
                    "openai-responses-gpt5",
                    "openai-responses",
                    "gpt-5",
                    responses_driver,
                )
                .with_cost_estimator(cost_estimator.clone()),
                EvalTarget::new("gemini-2-5-pro", "gemini", "gemini-2.5-pro", gemini_driver)
                    .with_cost_estimator(cost_estimator.clone()),
            ],
            Arc::new(ExpectationDispatchScorer),
            EvalRunConfig {
                mode,
                max_concurrency: 2,
                max_cases: None,
                max_advisory_cost_microunits: None,
            },
        )
        .await
        .expect("benchmark comparison must succeed");

        assert_eq!(output.comparison.targets.len(), 2);
        for rep in &output.comparison.targets {
            assert!(rep.warnings.is_empty(), "mode={prefix}: {:?}", rep.warnings);
            assert_eq!(rep.passed_count, 1);
        }
        assert_eq!(
            output.comparison.targets[0].total_advisory_cost_microunits,
            21_375
        );
        assert_eq!(
            output.comparison.targets[1].total_advisory_cost_microunits,
            21_560
        );

        let json_report = output.comparison.to_json_pretty().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_report).unwrap();
        assert_eq!(parsed["targets"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["targets"][0]["target_id"], "openai-responses-gpt5");
        assert_eq!(
            parsed["targets"][0]["total_advisory_cost_microunits"],
            21_375
        );
        assert_eq!(parsed["targets"][1]["target_id"], "gemini-2-5-pro");
        assert_eq!(
            parsed["targets"][1]["total_advisory_cost_microunits"],
            21_560
        );

        let md = output.comparison.to_markdown();
        assert!(md.contains("openai-responses-gpt5"), "{md}");
        assert!(md.contains("gemini-2-5-pro"), "{md}");
    }
}
