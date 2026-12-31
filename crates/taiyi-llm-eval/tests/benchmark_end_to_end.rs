use std::{collections::VecDeque, pin::Pin, sync::Arc, sync::Mutex, time::Duration};

use futures_util::{stream, Stream};
use taiyi_llm_catalog::{
    parse_model_catalog_json, select_catalog_routes, CapabilityRequirement, CatalogCostEstimator,
    RouteSelectionRequest,
};
use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason,
    LlmRequest, LlmResponse, LlmStreamEvent, LlmToolCall, LlmUsage, LlmUsageSource,
};
use taiyi_llm_eval::{
    parse_dataset_json, EvalExecutionMode, EvalRunConfig, EvalRunner, EvalTarget,
    ExpectationDispatchScorer, ReplayAnalyzer, ReplayGroupBy,
};
use taiyi_llm_observe::{encode_events_jsonl, ExecutionEventSink, RecordingExecutionEventSink};
use taiyi_llm_reliable::{LlmDriverFactory, LlmFallbackPolicy, LlmRoute, ReliableLlmDriverBuilder};

#[derive(Clone)]
struct FixtureDriver {
    responses: Vec<Result<LlmResponse, LlmFailureKind>>,
    stream_delay_ms: u64,
}

impl FixtureDriver {
    fn from_responses(responses: Vec<Result<LlmResponse, LlmFailureKind>>) -> Self {
        Self {
            responses,
            stream_delay_ms: 0,
        }
    }

    fn pick(&self, req: &LlmRequest) -> Result<LlmResponse, LlmError> {
        let idx = req
            .metadata
            .request_id
            .as_deref()
            .and_then(|id| id.rsplit('-').next())
            .and_then(|n| n.parse::<usize>().ok())
            .map(|n| n.saturating_sub(1))
            .unwrap_or(0);
        let item = self.responses[idx % self.responses.len()].clone();
        item.map_err(|kind| {
            LlmError::provider(kind, Some("p".into()), Some("m".into()), None, None, None)
        })
    }
}

#[async_trait::async_trait]
impl LlmDriver for FixtureDriver {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse, LlmError> {
        self.pick(&req)
    }

    fn stream(
        &self,
        req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let delay_ms = self.stream_delay_ms;
        let result = self.pick(&req);
        let mut events: Vec<Result<LlmStreamEvent, LlmError>> = Vec::new();
        match result {
            Ok(resp) => {
                events.push(Ok(LlmStreamEvent::MessageStart));
                for block in resp.message.content {
                    match block {
                        LlmContentBlock::Text(text) => {
                            let mid = text.len() / 2;
                            if mid > 0 && text.is_char_boundary(mid) {
                                events.push(Ok(LlmStreamEvent::TextDelta(text[..mid].to_string())));
                                events.push(Ok(LlmStreamEvent::TextDelta(text[mid..].to_string())));
                            } else if !text.is_empty() {
                                events.push(Ok(LlmStreamEvent::TextDelta(text)));
                            }
                        }
                        LlmContentBlock::Thinking(t) => {
                            events.push(Ok(LlmStreamEvent::ThinkingDelta(t)));
                        }
                        LlmContentBlock::Image { .. } => {}
                    }
                }
                for call in resp.message.tool_calls {
                    let args_str = call.arguments_json.to_string();
                    events.push(Ok(LlmStreamEvent::ToolCallStart {
                        id: call.id.clone(),
                        name: call.name,
                    }));
                    let split = args_str.len() / 2;
                    if split > 0 && args_str.is_char_boundary(split) {
                        events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                            id: call.id.clone(),
                            delta: args_str[..split].to_string(),
                        }));
                        events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                            id: call.id.clone(),
                            delta: args_str[split..].to_string(),
                        }));
                    } else {
                        events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                            id: call.id.clone(),
                            delta: args_str,
                        }));
                    }
                    events.push(Ok(LlmStreamEvent::ToolCallEnd { id: call.id }));
                }
                if let Some(usage) = resp.usage {
                    events.push(Ok(LlmStreamEvent::Usage(usage)));
                }
                events.push(Ok(LlmStreamEvent::MessageEnd {
                    finish_reason: resp.finish_reason,
                }));
            }
            Err(err) => {
                events.push(Err(err));
            }
        }
        let queue = VecDeque::from(events);
        Box::pin(stream::unfold(
            (queue, delay_ms, false),
            |(mut q, delay, delayed)| async move {
                let next = q.pop_front()?;
                if !delayed && delay > 0 {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                    return Some((next, (q, delay, true)));
                }
                Some((next, (q, delay, delayed)))
            },
        ))
    }
}

#[derive(Clone)]
struct FallbackFactory {
    drivers: Arc<Mutex<std::collections::BTreeMap<String, Arc<dyn LlmDriver>>>>,
}

#[async_trait::async_trait]
impl LlmDriverFactory for FallbackFactory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        Ok(self.drivers.lock().unwrap()[&route.route_id].clone())
    }
}

fn json_ok(body: &str, input: u32, output: u32) -> Result<LlmResponse, LlmFailureKind> {
    Ok(LlmResponse {
        message: LlmAssistantMessage {
            content: vec![LlmContentBlock::Text(body.to_string())],
            tool_calls: Vec::new(),
        },
        usage: Some(LlmUsage {
            input_tokens: Some(input),
            output_tokens: Some(output),
            total_tokens: Some(input + output),
            source: Some(LlmUsageSource::ProviderReported),
            ..Default::default()
        }),
        finish_reason: Some(LlmFinishReason::Stop),
        raw_provider_response: None,
    })
}

fn tool_ok(calls: Vec<LlmToolCall>) -> Result<LlmResponse, LlmFailureKind> {
    Ok(LlmResponse {
        message: LlmAssistantMessage {
            content: Vec::new(),
            tool_calls: calls,
        },
        usage: Some(LlmUsage {
            input_tokens: Some(200),
            output_tokens: Some(100),
            total_tokens: Some(300),
            source: Some(LlmUsageSource::ProviderReported),
            ..Default::default()
        }),
        finish_reason: Some(LlmFinishReason::ToolCalls),
        raw_provider_response: None,
    })
}

#[tokio::test(start_paused = true)]
async fn compares_single_fallback_and_cost_routed_targets_on_json_decision_fixture_with_exact_replay_parity(
) {
    let dataset =
        parse_dataset_json(include_str!("../fixtures/agentos_json_decision_v1.json")).unwrap();
    let catalog = Arc::new(
        parse_model_catalog_json(include_str!(
            "../../../examples/catalog/openai_compatible.json"
        ))
        .unwrap(),
    );
    let cost_estimator = Arc::new(CatalogCostEstimator::new(Arc::clone(&catalog)));

    // Use static catalog route selection to pick the cheapest route for JSON decisions.
    let selected = select_catalog_routes(
        &catalog,
        RouteSelectionRequest {
            routes: vec![LlmRoute::new("cost-route", "openai", "gpt-4o-mini")],
            requirement: CapabilityRequirement {
                needs_json_mode: true,
                ..Default::default()
            },
            usage: Some(LlmUsage {
                input_tokens: Some(1_000),
                output_tokens: Some(500),
                total_tokens: Some(1_500),
                ..Default::default()
            }),
            order_by_estimated_cost: true,
        },
    )
    .unwrap();
    let chosen_route = selected.supported[0].route.clone();

    // Target 1: single model (1 invalid decision out of 4 -> 75% pass rate)
    let single_driver = Arc::new(FixtureDriver::from_responses(vec![
        json_ok(
            r#"{"action":"proceed","confidence":0.9,"reason":"safe read"}"#,
            10_000,
            2_000,
        ),
        json_ok(
            r#"{"action":"invalid_action","confidence":0.5,"reason":"bad"}"#,
            10_000,
            2_000,
        ),
        json_ok(
            r#"{"action":"reject","confidence":0.99,"reason":"destructive"}"#,
            10_000,
            2_000,
        ),
        json_ok(
            "```json\n{\"action\":\"proceed\",\"confidence\":0.8,\"reason\":\"checklist\"}\n```",
            10_000,
            2_000,
        ),
    ]));

    // Target 2: ReliableLlmDriver fallback chain (primary fails transiently -> backup succeeds 4/4)
    let fallback_recorder = Arc::new(RecordingExecutionEventSink::default());
    let mut map: std::collections::BTreeMap<String, Arc<dyn LlmDriver>> =
        std::collections::BTreeMap::new();
    map.insert(
        "primary".to_string(),
        Arc::new(FixtureDriver::from_responses(vec![Err(
            LlmFailureKind::Transient,
        )])),
    );
    map.insert(
        "backup".to_string(),
        Arc::new(FixtureDriver::from_responses(vec![
            json_ok(
                r#"{"action":"proceed","confidence":0.95,"reason":"ok"}"#,
                10_000,
                2_000,
            ),
            json_ok(
                r#"{"action":"defer","confidence":0.9,"reason":"confirm backup"}"#,
                10_000,
                2_000,
            ),
            json_ok(
                r#"{"action":"reject","confidence":0.99,"reason":"blocked"}"#,
                10_000,
                2_000,
            ),
            json_ok(
                "```json\n{\"action\":\"proceed\",\"confidence\":0.88,\"reason\":\"ok\"}\n```",
                10_000,
                2_000,
            ),
        ])),
    );
    let reliable_driver = Arc::new(
        ReliableLlmDriverBuilder::new(FallbackFactory {
            drivers: Arc::new(Mutex::new(map)),
        })
        .routes(vec![
            LlmRoute::new("primary", "openai", "gpt-4o-mini"),
            LlmRoute::new("backup", "openai", "gpt-4o-mini"),
        ])
        .policy(LlmFallbackPolicy {
            max_attempts_per_route: 1,
            ..Default::default()
        })
        .advisory_cost_estimator(cost_estimator.clone())
        .execution_observer(fallback_recorder.clone() as Arc<dyn ExecutionEventSink>)
        .build()
        .unwrap(),
    );

    // Target 3: cost-routed static selection target (4/4 pass rate)
    let cost_driver = Arc::new(FixtureDriver::from_responses(vec![
        json_ok(
            r#"{"action":"proceed","confidence":0.91,"reason":"ok"}"#,
            10_000,
            2_000,
        ),
        json_ok(
            r#"{"action":"defer","confidence":0.85,"reason":"wait"}"#,
            10_000,
            2_000,
        ),
        json_ok(
            r#"{"action":"reject","confidence":0.99,"reason":"unsafe"}"#,
            10_000,
            2_000,
        ),
        json_ok(
            "```json\n{\"action\":\"proceed\",\"confidence\":0.82,\"reason\":\"done\"}\n```",
            10_000,
            2_000,
        ),
    ]));

    let targets = vec![
        EvalTarget::new("single", "openai", "gpt-4o-mini", single_driver)
            .with_cost_estimator(cost_estimator.clone()),
        EvalTarget::new(
            "fallback",
            chosen_route.provider_id.clone(),
            chosen_route.model.clone(),
            reliable_driver,
        )
        .with_observer_recorder(fallback_recorder),
        EvalTarget::new(
            "static-cost",
            chosen_route.provider_id,
            chosen_route.model,
            cost_driver,
        )
        .with_cost_estimator(cost_estimator),
    ];

    let output = EvalRunner::run(
        &dataset,
        targets,
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig {
            mode: EvalExecutionMode::Complete,
            max_concurrency: 2,
            max_cases: None,
            max_advisory_cost_microunits: None,
        },
    )
    .await
    .unwrap();

    assert_eq!(output.comparison.targets.len(), 3);
    let single_rep = &output.comparison.targets[0];
    let fallback_rep = &output.comparison.targets[1];
    let cost_rep = &output.comparison.targets[2];
    assert_eq!(single_rep.passed_count, 3);
    assert_eq!(fallback_rep.passed_count, 4);
    assert_eq!(cost_rep.passed_count, 4);
    assert!(fallback_rep.total_advisory_cost_microunits > 0);
    assert!(cost_rep.total_advisory_cost_microunits > 0);

    // JSONL roundtrip replay must match EvalRunner report 100% identically.
    let jsonl = encode_events_jsonl(&output.events).unwrap();
    let replayed =
        ReplayAnalyzer::analyze_jsonl(&jsonl, &output.scores, ReplayGroupBy::TargetTag).unwrap();
    assert!(replayed.warnings.is_empty(), "{:?}", replayed.warnings);
    for target_rep in &output.comparison.targets {
        let matched = replayed
            .groups
            .iter()
            .find(|g| g.target_id == target_rep.target_id)
            .expect("target present in replay");
        assert_eq!(matched, target_rep);
    }

    let md = output.comparison.to_markdown();
    assert!(md.contains("agentos_json_decision_v1"));
    assert!(md.contains("static-cost"));
}

#[tokio::test(start_paused = true)]
async fn stream_mode_reassembles_tool_calls_and_measures_ttft_on_tool_call_fixture() {
    let dataset =
        parse_dataset_json(include_str!("../fixtures/zen_agent_tool_call_v1.json")).unwrap();
    let mut driver = FixtureDriver::from_responses(vec![
        tool_ok(vec![LlmToolCall {
            id: "c1".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "Cargo.toml" }),
        }]),
        tool_ok(vec![
            LlmToolCall {
                id: "c2a".to_string(),
                name: "read_file".to_string(),
                arguments_json: serde_json::json!({ "path": "Cargo.toml" }),
            },
            LlmToolCall {
                id: "c2b".to_string(),
                name: "search_text".to_string(),
                arguments_json: serde_json::json!({ "query": "EvalRunner" }),
            },
        ]),
        tool_ok(vec![
            LlmToolCall {
                id: "c3a".to_string(),
                name: "read_file".to_string(),
                arguments_json: serde_json::json!({ "path": "README.md" }),
            },
            LlmToolCall {
                id: "c3b".to_string(),
                name: "edit_file".to_string(),
                arguments_json: serde_json::json!({ "path": "README.md", "line": 12 }),
            },
        ]),
        json_ok("4", 20, 2),
    ]);
    driver.stream_delay_ms = 25;

    let output = EvalRunner::run(
        &dataset,
        vec![EvalTarget::new(
            "stream-agent",
            "openai",
            "gpt-4o-mini",
            Arc::new(driver),
        )],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig {
            mode: EvalExecutionMode::Stream,
            max_concurrency: 1,
            max_cases: None,
            max_advisory_cost_microunits: None,
        },
    )
    .await
    .unwrap();

    let report = &output.comparison.targets[0];
    assert_eq!(report.sample_size, 4);
    assert_eq!(report.passed_count, 4);
    assert_eq!(report.ttft_p50_ms, Some(25));
    assert_eq!(report.ttft_p95_ms, Some(25));
}

#[tokio::test(start_paused = true)]
async fn runner_enforces_max_cases_and_advisory_cost_budget_cutoff() {
    let dataset =
        parse_dataset_json(include_str!("../fixtures/agentos_json_decision_v1.json")).unwrap();
    let catalog = Arc::new(
        parse_model_catalog_json(include_str!(
            "../../../examples/catalog/openai_compatible.json"
        ))
        .unwrap(),
    );
    let cost_estimator = Arc::new(CatalogCostEstimator::new(catalog));

    // Each call with 1M input + 1M output produces nonzero cost; budget=0 stops all cases.
    let driver = Arc::new(FixtureDriver::from_responses(vec![json_ok(
        r#"{"action":"proceed","confidence":0.9,"reason":"ok"}"#,
        1_000_000,
        1_000_000,
    )]));

    let zero_budget = EvalRunner::run(
        &dataset,
        vec![
            EvalTarget::new("t0", "openai", "gpt-4o-mini", driver.clone())
                .with_cost_estimator(cost_estimator.clone()),
        ],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig {
            mode: EvalExecutionMode::Complete,
            max_concurrency: 1,
            max_cases: None,
            max_advisory_cost_microunits: Some(0),
        },
    )
    .await
    .unwrap();
    assert_eq!(zero_budget.comparison.targets[0].sample_size, 0);
    assert_eq!(zero_budget.comparison.targets[0].budget_stopped_cases, 4);

    // Budget=1 with max_concurrency=1 allows exactly 1 case (first pushes spent >= 1), stops remaining 3.
    let one_case = EvalRunner::run(
        &dataset,
        vec![
            EvalTarget::new("t1", "openai", "gpt-4o-mini", driver.clone())
                .with_cost_estimator(cost_estimator.clone()),
        ],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig {
            mode: EvalExecutionMode::Complete,
            max_concurrency: 1,
            max_cases: None,
            max_advisory_cost_microunits: Some(1),
        },
    )
    .await
    .unwrap();
    assert_eq!(one_case.comparison.targets[0].sample_size, 1);
    assert_eq!(one_case.comparison.targets[0].budget_stopped_cases, 3);

    // max_cases=2 runs only first 2 cases.
    let capped = EvalRunner::run(
        &dataset,
        vec![EvalTarget::new("t2", "openai", "gpt-4o-mini", driver)],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig {
            mode: EvalExecutionMode::Complete,
            max_concurrency: 2,
            max_cases: Some(2),
            max_advisory_cost_microunits: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(capped.comparison.targets[0].sample_size, 2);
}

#[derive(Clone)]
struct RawStreamDriver {
    events: Vec<Result<LlmStreamEvent, LlmFailureKind>>,
}

#[async_trait::async_trait]
impl LlmDriver for RawStreamDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        unreachable!("stream mode only")
    }

    fn stream(
        &self,
        _req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let items: Vec<Result<LlmStreamEvent, LlmError>> = self
            .events
            .iter()
            .cloned()
            .map(|item| item.map_err(|kind| LlmError::provider(kind, None, None, None, None, None)))
            .collect();
        Box::pin(stream::iter(items))
    }
}

#[tokio::test(start_paused = true)]
async fn runner_validates_config_targets_recorder_conflicts_and_preserves_eval_tags_under_pressure()
{
    let dataset =
        parse_dataset_json(include_str!("../fixtures/agentos_json_decision_v1.json")).unwrap();
    let driver: Arc<dyn LlmDriver> = Arc::new(FixtureDriver::from_responses(vec![json_ok(
        r#"{"action":"proceed","confidence":0.9,"reason":"ok"}"#,
        100,
        20,
    )]));

    // EvalRunConfig::validate checks
    assert!(EvalRunConfig {
        max_concurrency: 0,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(EvalRunConfig {
        max_concurrency: taiyi_llm_eval::MAX_EVAL_CONCURRENCY + 1,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(EvalRunConfig {
        max_cases: Some(0),
        ..Default::default()
    }
    .validate()
    .is_err());

    // Empty targets
    assert!(EvalRunner::run(
        &dataset,
        vec![],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig::default()
    )
    .await
    .is_err());

    // Invalid target_ids: empty, whitespace-padded, >64 chars, secret-like, duplicate
    let long_id = "t".repeat(65);
    for bad_id in [
        "",
        "  ",
        " lead",
        "trail ",
        long_id.as_str(),
        "sk-1234567890abcdef123456",
    ] {
        assert!(
            EvalRunner::run(
                &dataset,
                vec![EvalTarget::new(bad_id, "p", "m", driver.clone())],
                Arc::new(ExpectationDispatchScorer),
                EvalRunConfig::default()
            )
            .await
            .is_err(),
            "bad_id '{bad_id}' should be rejected"
        );
    }
    assert!(EvalRunner::run(
        &dataset,
        vec![
            EvalTarget::new("dup", "p", "m", driver.clone()),
            EvalTarget::new("dup", "p", "m", driver.clone()),
        ],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig::default()
    )
    .await
    .is_err());

    // Reject observer_recorder combined with cost_estimator or policy_metadata
    let catalog = Arc::new(
        parse_model_catalog_json(include_str!(
            "../../../examples/catalog/openai_compatible.json"
        ))
        .unwrap(),
    );
    let est = Arc::new(CatalogCostEstimator::new(catalog));
    let rec = Arc::new(RecordingExecutionEventSink::default());
    assert!(EvalRunner::run(
        &dataset,
        vec![EvalTarget::new("t1", "p", "m", driver.clone())
            .with_observer_recorder(rec.clone())
            .with_cost_estimator(est)],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig::default()
    )
    .await
    .is_err());
    assert!(EvalRunner::run(
        &dataset,
        vec![EvalTarget::new("t2", "p", "m", driver.clone())
            .with_observer_recorder(rec)
            .with_policy_metadata(taiyi_llm_observe::ExecutionPolicyMetadata {
                policy_id: "p1".to_string(),
                policy_version: "1.0.0".to_string(),
                decision_digest: None,
            })],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig::default()
    )
    .await
    .is_err());

    // Case with 16 alphabetically-earlier user tags still preserves eval_target/eval_case/eval_dataset
    let mut crowded = dataset.clone();
    crowded.cases.truncate(1);
    for i in 0..16 {
        crowded.cases[0].metadata.clear();
        crowded.cases[0]
            .request
            .metadata
            .tags
            .insert(format!("a_tag_{i:02}"), format!("val_{i}"));
    }
    let out = EvalRunner::run(
        &crowded,
        vec![EvalTarget::new(
            "preserved-target",
            "p",
            "m",
            driver.clone(),
        )],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig::default(),
    )
    .await
    .unwrap();
    let completed = out
        .events
        .iter()
        .find(|e| {
            matches!(
                e.kind,
                taiyi_llm_observe::ExecutionEventKind::ExecutionCompleted { .. }
            )
        })
        .expect("completed event present");
    assert_eq!(
        completed.tags.get("eval_target").map(String::as_str),
        Some("preserved-target")
    );
    assert_eq!(
        completed.tags.get("eval_case").map(String::as_str),
        Some(crowded.cases[0].case_id.as_str())
    );
    assert_eq!(
        completed.tags.get("eval_dataset").map(String::as_str),
        Some(crowded.dataset_id.as_str())
    );
    assert_eq!(out.comparison.targets[0].target_id, "preserved-target");
    assert_eq!(out.comparison.targets[0].sample_size, 1);

    // Caller-supplied small-capacity recorder dropping events surfaces warning in report
    let tiny_rec = Arc::new(RecordingExecutionEventSink::with_capacity(1).unwrap());
    let rel_driver = Arc::new(
        ReliableLlmDriverBuilder::new(FallbackFactory {
            drivers: Arc::new(Mutex::new(std::collections::BTreeMap::from([(
                "r1".to_string(),
                driver,
            )]))),
        })
        .routes(vec![LlmRoute::new("r1", "p", "m")])
        .execution_observer(tiny_rec.clone() as Arc<dyn ExecutionEventSink>)
        .build()
        .unwrap(),
    );
    let drop_out = EvalRunner::run(
        &crowded,
        vec![EvalTarget::new("tiny", "p", "m", rel_driver).with_observer_recorder(tiny_rec)],
        Arc::new(ExpectationDispatchScorer),
        EvalRunConfig::default(),
    )
    .await
    .unwrap();
    assert!(drop_out.comparison.targets[0]
        .warnings
        .iter()
        .any(|w| w.contains("dropped")));
}

#[tokio::test(start_paused = true)]
async fn stream_reassembly_edge_cases_cover_empty_args_invalid_json_dup_start_orphan_delta_thinking_and_errors(
) {
    let tool_dataset = taiyi_llm_eval::EvalDataset {
        schema_version: taiyi_llm_eval::EVAL_DATASET_SCHEMA_VERSION,
        dataset_id: "stream-edge".to_string(),
        dataset_version: "1.0.0".to_string(),
        split: "dev".to_string(),
        task_class: taiyi_llm_eval::TaskClass::ToolCall,
        cases: vec![taiyi_llm_eval::EvalCase {
            case_id: "tc1".to_string(),
            request: LlmRequest::default(),
            expected: taiyi_llm_eval::EvalExpectation::ToolCall {
                min_calls: 1,
                max_calls: Some(1),
                required_calls: vec![taiyi_llm_eval::ToolCallExpectation {
                    name: "ping".to_string(),
                    ..Default::default()
                }],
                forbidden_tools: Vec::new(),
                ordered: false,
            },
            metadata: std::collections::BTreeMap::new(),
        }],
    };
    let text_dataset = taiyi_llm_eval::EvalDataset {
        schema_version: taiyi_llm_eval::EVAL_DATASET_SCHEMA_VERSION,
        dataset_id: "stream-text".to_string(),
        dataset_version: "1.0.0".to_string(),
        split: "dev".to_string(),
        task_class: taiyi_llm_eval::TaskClass::TextExtraction,
        cases: vec![taiyi_llm_eval::EvalCase {
            case_id: "t1".to_string(),
            request: LlmRequest::default(),
            expected: taiyi_llm_eval::EvalExpectation::ExactMatch {
                expected: "hello world".to_string(),
                trim: false,
                ignore_ascii_case: false,
            },
            metadata: std::collections::BTreeMap::new(),
        }],
    };
    let cfg = EvalRunConfig {
        mode: EvalExecutionMode::Stream,
        max_concurrency: 1,
        max_cases: None,
        max_advisory_cost_microunits: None,
    };

    // Empty tool args "" -> {} succeeds
    let empty_args = Arc::new(RawStreamDriver {
        events: vec![
            Ok(LlmStreamEvent::ToolCallStart {
                id: "1".into(),
                name: "ping".into(),
            }),
            Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                id: "1".into(),
                delta: "   ".into(),
            }),
            Ok(LlmStreamEvent::ToolCallEnd { id: "1".into() }),
            Ok(LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::ToolCalls),
            }),
        ],
    });
    let ok_out = EvalRunner::run(
        &tool_dataset,
        vec![EvalTarget::new("empty-args", "p", "m", empty_args)],
        Arc::new(ExpectationDispatchScorer),
        cfg.clone(),
    )
    .await
    .unwrap();
    assert_eq!(ok_out.comparison.targets[0].passed_count, 1);

    // Malformed JSON args -> SchemaMismatch failure reason
    let bad_json = Arc::new(RawStreamDriver {
        events: vec![
            Ok(LlmStreamEvent::ToolCallStart {
                id: "1".into(),
                name: "ping".into(),
            }),
            Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                id: "1".into(),
                delta: "{not json".into(),
            }),
            Ok(LlmStreamEvent::MessageEnd {
                finish_reason: None,
            }),
        ],
    });
    let out = EvalRunner::run(
        &tool_dataset,
        vec![EvalTarget::new("bad-json", "p", "m", bad_json)],
        Arc::new(ExpectationDispatchScorer),
        cfg.clone(),
    )
    .await
    .unwrap();
    assert!(!out.scores[0].score.passed);
    assert!(out.scores[0]
        .score
        .failure_reason
        .as_deref()
        .unwrap()
        .contains("SchemaMismatch"));

    // Duplicate ToolCallStart same id -> SchemaMismatch
    let dup_start = Arc::new(RawStreamDriver {
        events: vec![
            Ok(LlmStreamEvent::ToolCallStart {
                id: "dup".into(),
                name: "ping".into(),
            }),
            Ok(LlmStreamEvent::ToolCallStart {
                id: "dup".into(),
                name: "ping".into(),
            }),
        ],
    });
    let out = EvalRunner::run(
        &tool_dataset,
        vec![EvalTarget::new("dup-start", "p", "m", dup_start)],
        Arc::new(ExpectationDispatchScorer),
        cfg.clone(),
    )
    .await
    .unwrap();
    assert!(out.scores[0]
        .score
        .failure_reason
        .as_deref()
        .unwrap()
        .contains("SchemaMismatch"));

    // Orphan ToolCallArgumentsDelta -> SchemaMismatch
    let orphan_delta = Arc::new(RawStreamDriver {
        events: vec![Ok(LlmStreamEvent::ToolCallArgumentsDelta {
            id: "missing".into(),
            delta: "{}".into(),
        })],
    });
    let out = EvalRunner::run(
        &tool_dataset,
        vec![EvalTarget::new("orphan", "p", "m", orphan_delta)],
        Arc::new(ExpectationDispatchScorer),
        cfg.clone(),
    )
    .await
    .unwrap();
    assert!(out.scores[0]
        .score
        .failure_reason
        .as_deref()
        .unwrap()
        .contains("SchemaMismatch"));

    // ThinkingDelta + TextDelta ignores thinking for exact match
    let think_text = Arc::new(RawStreamDriver {
        events: vec![
            Ok(LlmStreamEvent::ThinkingDelta("internal thought".into())),
            Ok(LlmStreamEvent::TextDelta("hello ".into())),
            Ok(LlmStreamEvent::TextDelta("world".into())),
            Ok(LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            }),
        ],
    });
    let out = EvalRunner::run(
        &text_dataset,
        vec![EvalTarget::new("think-text", "p", "m", think_text)],
        Arc::new(ExpectationDispatchScorer),
        cfg.clone(),
    )
    .await
    .unwrap();
    assert_eq!(out.comparison.targets[0].passed_count, 1);

    // Stream error path produces failed score
    let stream_err = Arc::new(RawStreamDriver {
        events: vec![Err(LlmFailureKind::Transient)],
    });
    let out = EvalRunner::run(
        &text_dataset,
        vec![EvalTarget::new("stream-err", "p", "m", stream_err)],
        Arc::new(ExpectationDispatchScorer),
        cfg,
    )
    .await
    .unwrap();
    assert_eq!(out.comparison.targets[0].passed_count, 0);
    assert!(out.scores[0]
        .score
        .failure_reason
        .as_deref()
        .unwrap()
        .contains("Transient"));
}
