use std::{
    collections::{BTreeMap, VecDeque},
    pin::Pin,
    sync::{Arc, Mutex},
    time::Duration,
};

use futures_util::{stream, Stream, StreamExt};
use taiyi_llm_core::{
    LlmAssistantMessage, LlmCancellation, LlmContentBlock, LlmDriver, LlmError, LlmFailureKind,
    LlmFinishReason, LlmRequest, LlmRequestMetadata, LlmResponse, LlmStreamEvent, LlmUsage,
    LlmUsageSource,
};
use taiyi_llm_observe::{
    AdvisoryCostEstimator, AdvisoryCostSummary, ExecutionEvent, ExecutionEventKind,
    ExecutionEventSink, ExecutionOutcome, ExecutionPolicyMetadata, ObserveError, ObserverMode,
    RecordingExecutionEventSink, RouteSelectionKind,
};
use taiyi_llm_reliable::{
    CredentialCooldownPolicy, CredentialPool, CredentialRef, FallbackRevertPolicy,
    LlmDriverFactory, LlmFallbackPolicy, LlmRoute, ProfileSuppressRegistry,
    RecordingFallbackEventSink, ReliableLlmDriverBuilder,
};

#[derive(Clone)]
struct FixedCostEstimator;

impl AdvisoryCostEstimator for FixedCostEstimator {
    fn estimate(
        &self,
        _provider_id: &str,
        _model: &str,
        usage: &LlmUsage,
    ) -> Option<AdvisoryCostSummary> {
        let input = u64::from(usage.input_tokens?);
        let output = u64::from(usage.output_tokens?);
        Some(AdvisoryCostSummary {
            input_cost_microunits: input * 2,
            output_cost_microunits: output * 5,
            total_cost_microunits: input * 2 + output * 5,
            currency: "USD".to_string(),
            effective_date: "2026-12-31".to_string(),
            source_label: Some("fixed-test-estimator".to_string()),
            ..Default::default()
        })
    }
}

#[derive(Clone)]
enum CompletePlan {
    Ok {
        delay_ms: u64,
        usage: Option<LlmUsage>,
        finish_reason: Option<LlmFinishReason>,
    },
    Err {
        delay_ms: u64,
        kind: LlmFailureKind,
        status: Option<u16>,
        excerpt: Option<&'static str>,
        retry_after_ms: Option<u64>,
    },
    RawErr {
        delay_ms: u64,
        kind: RawErrKind,
    },
    PendingForever,
}

#[derive(Clone)]
enum RawErrKind {
    Cancelled(&'static str),
    DeadlineExceeded(u64),
}

#[derive(Clone)]
enum StreamStep {
    SleepMs(u64),
    Event(LlmStreamEvent),
    Err(LlmFailureKind),
    RawErr(RawErrKind),
    WaitGate(Arc<tokio::sync::Notify>),
}

#[derive(Clone)]
struct ScriptedDriver {
    complete_plan: CompletePlan,
    stream_steps: Vec<StreamStep>,
}

#[async_trait::async_trait]
impl LlmDriver for ScriptedDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        match &self.complete_plan {
            CompletePlan::Ok {
                delay_ms,
                usage,
                finish_reason,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                Ok(LlmResponse {
                    message: LlmAssistantMessage {
                        content: vec![LlmContentBlock::Text("ok".to_string())],
                        tool_calls: Vec::new(),
                    },
                    usage: usage.clone(),
                    finish_reason: finish_reason.clone(),
                    raw_provider_response: None,
                })
            }
            CompletePlan::Err {
                delay_ms,
                kind,
                status,
                excerpt,
                retry_after_ms,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                Err(LlmError::provider(
                    kind.clone(),
                    Some("provider".to_string()),
                    Some("model".to_string()),
                    *status,
                    excerpt.map(str::to_string),
                    *retry_after_ms,
                ))
            }
            CompletePlan::RawErr { delay_ms, kind } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                match kind {
                    RawErrKind::Cancelled(msg) => Err(LlmError::cancelled(*msg)),
                    RawErrKind::DeadlineExceeded(ms) => Err(LlmError::deadline_exceeded(*ms)),
                }
            }
            CompletePlan::PendingForever => std::future::pending().await,
        }
    }

    fn stream(
        &self,
        _req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let steps = VecDeque::from(self.stream_steps.clone());
        Box::pin(stream::unfold(steps, |mut steps| async move {
            while let Some(step) = steps.pop_front() {
                match step {
                    StreamStep::SleepMs(ms) => {
                        tokio::time::sleep(Duration::from_millis(ms)).await;
                    }
                    StreamStep::WaitGate(gate) => {
                        gate.notified().await;
                    }
                    StreamStep::Event(ev) => return Some((Ok(ev), steps)),
                    StreamStep::Err(kind) => {
                        return Some((
                            Err(LlmError::provider(kind, None, None, Some(503), None, None)),
                            steps,
                        ));
                    }
                    StreamStep::RawErr(kind) => {
                        let err = match kind {
                            RawErrKind::Cancelled(msg) => LlmError::cancelled(msg),
                            RawErrKind::DeadlineExceeded(ms) => LlmError::deadline_exceeded(ms),
                        };
                        return Some((Err(err), steps));
                    }
                }
            }
            None
        }))
    }
}

#[derive(Clone, Default)]
struct ScriptedFactory {
    plans: Arc<Mutex<VecDeque<ScriptedDriver>>>,
}

impl ScriptedFactory {
    fn from_plans(plans: Vec<ScriptedDriver>) -> Self {
        Self {
            plans: Arc::new(Mutex::new(VecDeque::from(plans))),
        }
    }
}

#[async_trait::async_trait]
impl LlmDriverFactory for ScriptedFactory {
    async fn build_driver(&self, _route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        let plan = self
            .plans
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted driver plan exhausted");
        Ok(Arc::new(plan))
    }
}

fn assert_started_completed_pairing(events: &[ExecutionEvent]) {
    let started = events
        .iter()
        .filter(|e| matches!(e.kind, ExecutionEventKind::ExecutionStarted { .. }))
        .count();
    let completed = events
        .iter()
        .filter(|e| matches!(e.kind, ExecutionEventKind::ExecutionCompleted { .. }))
        .count();
    assert_eq!(
        started, 1,
        "expected exactly 1 ExecutionStarted: {events:?}"
    );
    assert_eq!(
        completed, 1,
        "expected exactly 1 ExecutionCompleted: {events:?}"
    );
    assert!(matches!(
        events.first().unwrap().kind,
        ExecutionEventKind::ExecutionStarted { .. }
    ));
    assert!(matches!(
        events.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted { .. }
    ));
    // All events share the same execution_id and strictly increasing sequence numbers.
    let exec_id = &events[0].execution_id;
    for (idx, ev) in events.iter().enumerate() {
        assert_eq!(&ev.execution_id, exec_id);
        assert_eq!(ev.sequence, (idx as u64) + 1);
    }
}

#[tokio::test(start_paused = true)]
async fn complete_success_emits_full_lifecycle_with_usage_cost_and_policy() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let factory = ScriptedFactory::from_plans(vec![ScriptedDriver {
        complete_plan: CompletePlan::Ok {
            delay_ms: 150,
            usage: Some(LlmUsage {
                input_tokens: Some(100),
                output_tokens: Some(40),
                total_tokens: Some(140),
                source: Some(LlmUsageSource::ProviderReported),
                ..Default::default()
            }),
            finish_reason: Some(LlmFinishReason::Stop),
        },
        stream_steps: Vec::new(),
    }]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .execution_observer(observer.clone())
        .advisory_cost_estimator(Arc::new(FixedCostEstimator))
        .execution_policy_metadata(ExecutionPolicyMetadata {
            policy_id: "static-primary".to_string(),
            policy_version: "v1".to_string(),
            decision_digest: Some("sha256:1234".to_string()),
        })
        .build()
        .unwrap();

    let mut tags = BTreeMap::new();
    tags.insert("task_class".to_string(), "json_decision".to_string());
    let req = LlmRequest::default().with_metadata(LlmRequestMetadata {
        request_id: Some("req-1".to_string()),
        execution_id: Some("exec-custom-1".to_string()),
        parent_execution_id: Some("exec-root-0".to_string()),
        tags,
        ..Default::default()
    });

    driver.complete(req).await.unwrap();

    let events = observer.events();
    assert_started_completed_pairing(&events);
    assert_eq!(events[0].execution_id, "exec-custom-1");
    assert_eq!(
        events[0].parent_execution_id.as_deref(),
        Some("exec-root-0")
    );
    assert_eq!(events[0].request_id.as_deref(), Some("req-1"));
    assert_eq!(
        events[0].tags.get("task_class").map(String::as_str),
        Some("json_decision")
    );
    assert_eq!(
        events[0].policy.as_ref().unwrap().policy_id,
        "static-primary"
    );

    let kinds: Vec<&str> = events.iter().map(ExecutionEvent::event_type).collect();
    assert_eq!(
        kinds,
        vec![
            "execution_started",
            "route_selected",
            "attempt_started",
            "attempt_completed",
            "execution_completed",
        ]
    );

    match &events[4].kind {
        ExecutionEventKind::ExecutionCompleted {
            outcome,
            total_latency_ms,
            ttft_ms,
            total_attempts,
            final_route_id,
            advisory_cost,
            finish_reason,
            ..
        } => {
            assert_eq!(*outcome, ExecutionOutcome::Succeeded);
            assert_eq!(*total_latency_ms, 150);
            assert_eq!(*ttft_ms, None);
            assert_eq!(*total_attempts, 1);
            assert_eq!(final_route_id.as_deref(), Some("primary"));
            assert_eq!(*finish_reason, Some(LlmFinishReason::Stop));
            assert_eq!(advisory_cost.as_ref().unwrap().total_cost_microunits, 400);
        }
        other => panic!("unexpected event: {other:?}"),
    }
}

#[tokio::test(start_paused = true)]
async fn stream_success_emits_ttft_usage_advisory_cost_and_exact_pairing() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let usage = LlmUsage {
        input_tokens: Some(50),
        output_tokens: Some(20),
        total_tokens: Some(70),
        source: Some(LlmUsageSource::ProviderReported),
        ..Default::default()
    };
    let factory = ScriptedFactory::from_plans(vec![ScriptedDriver {
        complete_plan: CompletePlan::PendingForever,
        stream_steps: vec![
            StreamStep::Event(LlmStreamEvent::MessageStart),
            StreamStep::SleepMs(120),
            StreamStep::Event(LlmStreamEvent::TextDelta("hello".to_string())),
            StreamStep::SleepMs(300),
            StreamStep::Event(LlmStreamEvent::Usage(usage.clone())),
            StreamStep::Event(LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            }),
        ],
    }]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .execution_observer(observer.clone())
        .advisory_cost_estimator(Arc::new(FixedCostEstimator))
        .build()
        .unwrap();

    let items: Vec<_> = driver.stream(LlmRequest::default()).collect().await;
    assert!(items.iter().all(Result::is_ok), "{items:?}");

    let events = observer.events();
    assert_started_completed_pairing(&events);
    let kinds: Vec<&str> = events.iter().map(ExecutionEvent::event_type).collect();
    assert_eq!(
        kinds,
        vec![
            "execution_started",
            "route_selected",
            "attempt_started",
            "first_token",
            "attempt_completed",
            "execution_completed",
        ]
    );
    assert!(matches!(
        events[3].kind,
        ExecutionEventKind::FirstToken { ttft_ms: 120, .. }
    ));
    match &events[5].kind {
        ExecutionEventKind::ExecutionCompleted {
            outcome,
            total_latency_ms,
            ttft_ms,
            usage: final_usage,
            advisory_cost,
            ..
        } => {
            assert_eq!(*outcome, ExecutionOutcome::Succeeded);
            assert_eq!(*total_latency_ms, 420);
            assert_eq!(*ttft_ms, Some(120));
            assert_eq!(final_usage.as_ref(), Some(&usage));
            assert_eq!(advisory_cost.as_ref().unwrap().total_cost_microunits, 200);
        }
        other => panic!("unexpected event: {other:?}"),
    }
}

#[tokio::test(start_paused = true)]
async fn retry_cooldown_and_fallback_emit_all_expected_events_alongside_legacy_sink() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let legacy_sink = Arc::new(RecordingFallbackEventSink::default());
    let pool = CredentialPool::new(vec![
        CredentialRef::Env { name: "K1".into() },
        CredentialRef::Env { name: "K2".into() },
    ]);
    let factory = ScriptedFactory::from_plans(vec![
        ScriptedDriver {
            complete_plan: CompletePlan::Err {
                delay_ms: 25,
                kind: LlmFailureKind::RateLimited {
                    retry_after_ms: Some(10),
                },
                status: Some(429),
                excerpt: Some(r#"{"error":{"code":"rate_limit_exceeded"}}"#),
                retry_after_ms: Some(10),
            },
            stream_steps: Vec::new(),
        },
        ScriptedDriver {
            complete_plan: CompletePlan::Err {
                delay_ms: 30,
                kind: LlmFailureKind::AuthRejected,
                status: Some(401),
                excerpt: Some(r#"{"error":{"type":"invalid_api_key"}}"#),
                retry_after_ms: None,
            },
            stream_steps: Vec::new(),
        },
        ScriptedDriver {
            complete_plan: CompletePlan::Ok {
                delay_ms: 40,
                usage: None,
                finish_reason: Some(LlmFinishReason::Stop),
            },
            stream_steps: Vec::new(),
        },
    ]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![
            LlmRoute::new("primary", "openai", "gpt-4o-mini").with_credential_pool(pool),
            LlmRoute::new("backup", "anthropic", "claude-3-5-sonnet"),
        ])
        .policy(LlmFallbackPolicy {
            max_attempts_per_route: 2,
            base_backoff_ms: 10,
            max_backoff_ms: 100,
            ..Default::default()
        })
        .credential_cooldown(CredentialCooldownPolicy {
            rate_limit_cooldown_ms: 1_000,
            auth_rejected_cooldown_ms: 2_000,
        })
        .event_sink(legacy_sink.clone())
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    driver.complete(LlmRequest::default()).await.unwrap();

    // Legacy fallback sink still works without regression.
    assert_eq!(legacy_sink.events().len(), 3);

    let events = observer.events();
    assert_started_completed_pairing(&events);
    let kinds: Vec<&str> = events.iter().map(ExecutionEvent::event_type).collect();
    assert_eq!(
        kinds,
        vec![
            "execution_started",
            "route_selected",
            "attempt_started",
            "attempt_failed",
            "credential_cooled",
            "attempt_started",
            "attempt_failed",
            "credential_cooled",
            "route_selected",
            "attempt_started",
            "attempt_completed",
            "execution_completed",
        ]
    );
    assert!(matches!(
        &events[3].kind,
        ExecutionEventKind::AttemptFailed {
            diagnostic_code: Some(code),
            credential_rotated: true,
            status: Some(429),
            ..
        } if code == "rate_limit_exceeded"
    ));
    assert!(matches!(
        events[4].kind,
        ExecutionEventKind::CredentialCooled {
            cooldown_ms: 1_000,
            ..
        }
    ));
    assert!(matches!(
        events[5].kind,
        ExecutionEventKind::AttemptStarted {
            attempt: 2,
            credential_rotated: true,
            ..
        }
    ));
    assert!(matches!(
        events[8].kind,
        ExecutionEventKind::RouteSelected {
            selection_reason: RouteSelectionKind::Fallback,
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn half_open_probe_emits_half_open_probe_selection_reason() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let suppress = Arc::new(ProfileSuppressRegistry::default());
    suppress
        .suppress("primary", Duration::from_millis(500))
        .await;
    tokio::time::advance(Duration::from_millis(600)).await;

    let factory = ScriptedFactory::from_plans(vec![ScriptedDriver {
        complete_plan: CompletePlan::Ok {
            delay_ms: 10,
            usage: None,
            finish_reason: Some(LlmFinishReason::Stop),
        },
        stream_steps: Vec::new(),
    }]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .policy(LlmFallbackPolicy {
            revert_policy: FallbackRevertPolicy::AfterTtlMs(500),
            ..Default::default()
        })
        .suppress_registry(suppress)
        .half_open_probe(true)
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    driver.complete(LlmRequest::default()).await.unwrap();
    let events = observer.events();
    assert_started_completed_pairing(&events);
    assert!(matches!(
        events[1].kind,
        ExecutionEventKind::RouteSelected {
            selection_reason: RouteSelectionKind::HalfOpenProbe,
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn admission_rejection_emits_consistent_events_for_complete_and_stream() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let gate = Arc::new(tokio::sync::Notify::new());
    let factory = ScriptedFactory::from_plans(vec![ScriptedDriver {
        complete_plan: CompletePlan::PendingForever,
        stream_steps: vec![
            StreamStep::Event(LlmStreamEvent::MessageStart),
            StreamStep::WaitGate(gate.clone()),
            StreamStep::Event(LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            }),
        ],
    }]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .max_concurrent_requests(1)
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    // Hold the sole permit with an in-flight stream.
    let mut active = driver.stream(LlmRequest::default());
    assert!(active.next().await.unwrap().is_ok());

    observer.clear();
    let err = driver.complete(LlmRequest::default()).await.unwrap_err();
    assert_eq!(
        err.failure_kind(),
        Some(&LlmFailureKind::ProviderOverloaded)
    );
    let complete_events = observer.events();
    assert_started_completed_pairing(&complete_events);
    assert!(matches!(
        complete_events[1].kind,
        ExecutionEventKind::AdmissionRejected {
            max_concurrent_requests: 1
        }
    ));
    assert!(matches!(
        complete_events[2].kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::AdmissionRejected,
            ..
        }
    ));

    observer.clear();
    let stream_err = driver
        .stream(LlmRequest::default())
        .next()
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(
        stream_err.failure_kind(),
        Some(&LlmFailureKind::ProviderOverloaded)
    );
    let stream_events = observer.events();
    assert_started_completed_pairing(&stream_events);
    assert!(matches!(
        stream_events[1].kind,
        ExecutionEventKind::AdmissionRejected {
            max_concurrent_requests: 1
        }
    ));

    gate.notify_one();
    let _ = active.collect::<Vec<_>>().await;
}

#[tokio::test(start_paused = true)]
async fn deadline_exceeded_emits_deadline_without_spurious_drop_cancel() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let factory = ScriptedFactory::from_plans(vec![
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: Vec::new(),
        },
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: vec![
                StreamStep::Event(LlmStreamEvent::MessageStart),
                StreamStep::SleepMs(1_000),
                StreamStep::Event(LlmStreamEvent::MessageEnd {
                    finish_reason: Some(LlmFinishReason::Stop),
                }),
            ],
        },
    ]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    let mut req = LlmRequest::default();
    req.metadata.total_timeout_ms = Some(500);
    let err = driver.complete(req.clone()).await.unwrap_err();
    assert!(matches!(
        err,
        LlmError::DeadlineExceeded { timeout_ms: 500 }
    ));
    let complete_events = observer.events();
    assert_started_completed_pairing(&complete_events);
    assert!(complete_events.iter().any(|e| matches!(
        e.kind,
        ExecutionEventKind::DeadlineExceeded {
            timeout_ms: 500,
            elapsed_ms: 500,
            ..
        }
    )));
    assert!(matches!(
        complete_events.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::DeadlineExceeded,
            ..
        }
    ));

    observer.clear();
    let mut stream = driver.stream(req);
    assert!(stream.next().await.unwrap().is_ok());
    let stream_err = stream.next().await.unwrap().unwrap_err();
    assert!(matches!(
        stream_err,
        LlmError::DeadlineExceeded { timeout_ms: 500 }
    ));
    // Dropping timed-out stream must NOT emit a duplicate Cancelled event.
    drop(stream);
    let stream_events = observer.events();
    assert_started_completed_pairing(&stream_events);
    assert!(!stream_events
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::AttemptCancelled { .. })));
    assert!(matches!(
        stream_events.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::DeadlineExceeded,
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn pre_cancel_early_stream_drop_and_complete_future_drop_maintain_exact_pairing() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let gate = Arc::new(tokio::sync::Notify::new());
    let factory = ScriptedFactory::from_plans(vec![
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: vec![
                StreamStep::SleepMs(50),
                StreamStep::Event(LlmStreamEvent::TextDelta("partial".to_string())),
                StreamStep::WaitGate(gate.clone()),
            ],
        },
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: Vec::new(),
        },
        ScriptedDriver {
            complete_plan: CompletePlan::Ok {
                delay_ms: 0,
                usage: None,
                finish_reason: Some(LlmFinishReason::Stop),
            },
            stream_steps: Vec::new(),
        },
    ]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .max_concurrent_requests(1)
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    // 1. Pre-cancelled complete() emits Started -> AttemptCancelled -> Completed(Cancelled).
    let mut cancelled_req = LlmRequest::default();
    cancelled_req.metadata.cancellation = Some(LlmCancellation {
        reason: Some("user aborted".to_string()),
    });
    assert!(matches!(
        driver.complete(cancelled_req.clone()).await,
        Err(LlmError::Cancelled { .. })
    ));
    let pre_events = observer.events();
    assert_started_completed_pairing(&pre_events);
    assert!(matches!(
        &pre_events[1].kind,
        ExecutionEventKind::AttemptCancelled {
            reason: Some(reason),
            ..
        } if reason == "user aborted"
    ));

    // 2. Unpolled pre-cancelled stream emits ZERO events.
    observer.clear();
    let unpolled = driver.stream(cancelled_req.clone());
    drop(unpolled);
    assert!(observer.events().is_empty());

    // 3. Polled pre-cancelled stream emits Started -> AttemptCancelled -> Completed(Cancelled).
    let mut polled_cancel = driver.stream(cancelled_req);
    assert!(matches!(
        polled_cancel.next().await,
        Some(Err(LlmError::Cancelled { .. }))
    ));
    assert_started_completed_pairing(&observer.events());

    // 4. Dropping an active stream mid-flight releases permit and emits AttemptCancelled + Completed(Cancelled).
    observer.clear();
    let mut active_stream = driver.stream(LlmRequest::default());
    assert!(matches!(
        active_stream.next().await,
        Some(Ok(LlmStreamEvent::TextDelta(_)))
    ));
    drop(active_stream);
    let drop_stream_events = observer.events();
    assert_started_completed_pairing(&drop_stream_events);
    assert!(drop_stream_events
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::AttemptCancelled { .. })));
    assert!(matches!(
        drop_stream_events.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::Cancelled,
            ttft_ms: Some(50),
            ..
        }
    ));

    // 5. Dropping an in-flight complete() future releases permit and emits AttemptCancelled + Completed(Cancelled).
    observer.clear();
    {
        let mut fut = Box::pin(driver.complete(LlmRequest::default()));
        let poll_res = tokio::time::timeout(Duration::from_millis(20), &mut fut).await;
        assert!(poll_res.is_err());
        drop(fut);
    }
    let drop_complete_events = observer.events();
    assert_started_completed_pairing(&drop_complete_events);
    assert!(matches!(
        drop_complete_events.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::Cancelled,
            ..
        }
    ));

    // Permit was cleanly released by both drops, so the next call succeeds!
    driver.complete(LlmRequest::default()).await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn observer_modes_best_effort_vs_required_audit_and_post_visible_stream_failure() {
    struct AlwaysFailSink;
    impl ExecutionEventSink for AlwaysFailSink {
        fn emit(&self, _event: ExecutionEvent) -> Result<(), ObserveError> {
            Err(ObserveError::Custom {
                message: "audit offline".to_string(),
            })
        }
    }

    // 1. BestEffort never disrupts complete() or stream().
    let factory = ScriptedFactory::from_plans(vec![
        ScriptedDriver {
            complete_plan: CompletePlan::Ok {
                delay_ms: 0,
                usage: None,
                finish_reason: Some(LlmFinishReason::Stop),
            },
            stream_steps: Vec::new(),
        },
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: vec![StreamStep::Event(LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            })],
        },
    ]);
    let best_effort = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .execution_observer(Arc::new(AlwaysFailSink))
        .observer_mode(ObserverMode::BestEffort)
        .build()
        .unwrap();
    best_effort.complete(LlmRequest::default()).await.unwrap();
    let items: Vec<_> = best_effort.stream(LlmRequest::default()).collect().await;
    assert!(items.iter().all(Result::is_ok));

    // 2. RequiredAudit fails fast and does NOT leak permits or probes.
    let audit_factory = ScriptedFactory::from_plans(vec![]);
    let required_audit = ReliableLlmDriverBuilder::new(audit_factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .max_concurrent_requests(1)
        .execution_observer(Arc::new(AlwaysFailSink))
        .observer_mode(ObserverMode::RequiredAudit)
        .build()
        .unwrap();
    let err = required_audit
        .complete(LlmRequest::default())
        .await
        .unwrap_err();
    assert_eq!(err.failure_kind(), Some(&LlmFailureKind::NonRetryable));
    let stream_err = required_audit
        .stream(LlmRequest::default())
        .next()
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(
        stream_err.failure_kind(),
        Some(&LlmFailureKind::NonRetryable)
    );

    // 3. Stream error after first visible event emits AttemptFailed + ExecutionCompleted(Failed).
    let recorder = Arc::new(RecordingExecutionEventSink::default());
    let fail_stream_factory = ScriptedFactory::from_plans(vec![ScriptedDriver {
        complete_plan: CompletePlan::PendingForever,
        stream_steps: vec![
            StreamStep::Event(LlmStreamEvent::TextDelta("part".to_string())),
            StreamStep::Err(LlmFailureKind::Transient),
        ],
    }]);
    let driver = ReliableLlmDriverBuilder::new(fail_stream_factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .execution_observer(recorder.clone())
        .build()
        .unwrap();
    let items: Vec<_> = driver.stream(LlmRequest::default()).collect().await;
    assert_eq!(items.len(), 2);
    assert!(items[0].is_ok());
    assert!(items[1].is_err());

    let events = recorder.events();
    assert_started_completed_pairing(&events);
    assert!(events.iter().any(|e| matches!(
        &e.kind,
        ExecutionEventKind::AttemptFailed {
            stream_phase: Some(phase),
            ..
        } if phase == "after_visible_event"
    )));
    assert!(matches!(
        events.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::Failed,
            failure_kind: Some(LlmFailureKind::Transient),
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn complete_deadline_tie_emits_deadline_exceeded_not_succeeded() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    // Driver resolves at the exact deadline instant (500ms == total_timeout_ms).
    let factory = ScriptedFactory::from_plans(vec![ScriptedDriver {
        complete_plan: CompletePlan::Ok {
            delay_ms: 500,
            usage: None,
            finish_reason: Some(LlmFinishReason::Stop),
        },
        stream_steps: Vec::new(),
    }]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    let mut req = LlmRequest::default();
    req.metadata.total_timeout_ms = Some(500);
    let err = driver.complete(req).await.unwrap_err();
    assert!(matches!(
        err,
        LlmError::DeadlineExceeded { timeout_ms: 500 }
    ));

    let events = observer.events();
    assert_started_completed_pairing(&events);
    assert!(events.iter().any(|e| matches!(
        e.kind,
        ExecutionEventKind::DeadlineExceeded {
            timeout_ms: 500,
            ..
        }
    )));
    assert!(!events
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::AttemptCompleted { .. })));
    assert!(matches!(
        events.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::DeadlineExceeded,
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn upstream_cancelled_and_deadline_preserve_context_and_never_emit_spurious_attempt_failed() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let usage = LlmUsage {
        input_tokens: Some(12),
        output_tokens: Some(3),
        total_tokens: Some(15),
        ..Default::default()
    };
    let factory = ScriptedFactory::from_plans(vec![
        // 1. complete() receives upstream Cancelled mid-attempt
        ScriptedDriver {
            complete_plan: CompletePlan::RawErr {
                delay_ms: 35,
                kind: RawErrKind::Cancelled("upstream cancel"),
            },
            stream_steps: Vec::new(),
        },
        // 2. stream() receives upstream Cancelled after visible event + Usage
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: vec![
                StreamStep::Event(LlmStreamEvent::TextDelta("hi".to_string())),
                StreamStep::Event(LlmStreamEvent::Usage(usage.clone())),
                StreamStep::SleepMs(20),
                StreamStep::RawErr(RawErrKind::Cancelled("stream upstream cancel")),
            ],
        },
        // 3. stream() receives upstream DeadlineExceeded after visible event
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: vec![
                StreamStep::Event(LlmStreamEvent::TextDelta("hi".to_string())),
                StreamStep::RawErr(RawErrKind::DeadlineExceeded(300)),
            ],
        },
    ]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    // 1. complete() upstream Cancelled preserves active route/attempt & latency
    assert!(matches!(
        driver.complete(LlmRequest::default()).await,
        Err(LlmError::Cancelled { .. })
    ));
    let ev1 = observer.events();
    assert_started_completed_pairing(&ev1);
    assert!(!ev1
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::AttemptFailed { .. })));
    assert!(ev1.iter().any(|e| matches!(
        &e.kind,
        ExecutionEventKind::AttemptCancelled {
            route_id: Some(r),
            attempt: Some(1),
            latency_ms: 35,
            reason: Some(reason),
            ..
        } if r == "primary" && reason == "upstream cancel"
    )));
    assert!(matches!(
        &ev1.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::Cancelled,
            total_attempts: 1,
            final_route_id: Some(r),
            ..
        } if r == "primary"
    ));

    // 2. Post-visible stream upstream Cancelled: NO AttemptFailed, preserves route/attempt/usage
    observer.clear();
    let items: Vec<_> = driver.stream(LlmRequest::default()).collect().await;
    assert!(matches!(
        items.last(),
        Some(Err(LlmError::Cancelled { .. }))
    ));
    let ev2 = observer.events();
    assert_started_completed_pairing(&ev2);
    assert!(!ev2
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::AttemptFailed { .. })));
    assert!(matches!(
        &ev2.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::Cancelled,
            final_route_id: Some(r),
            usage: Some(u),
            ..
        } if r == "primary" && u == &usage
    ));

    // 3. Post-visible stream upstream DeadlineExceeded: NO AttemptFailed
    observer.clear();
    let items: Vec<_> = driver.stream(LlmRequest::default()).collect().await;
    assert!(matches!(
        items.last(),
        Some(Err(LlmError::DeadlineExceeded { timeout_ms: 300 }))
    ));
    let ev3 = observer.events();
    assert_started_completed_pairing(&ev3);
    assert!(!ev3
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::AttemptFailed { .. })));
    assert!(ev3.iter().any(|e| matches!(
        e.kind,
        ExecutionEventKind::DeadlineExceeded {
            timeout_ms: 300,
            ..
        }
    )));
}

#[tokio::test(start_paused = true)]
async fn drop_during_retry_backoff_does_not_misattribute_stale_attempt() {
    let observer = Arc::new(RecordingExecutionEventSink::default());
    let factory = ScriptedFactory::from_plans(vec![ScriptedDriver {
        complete_plan: CompletePlan::Err {
            delay_ms: 10,
            kind: LlmFailureKind::Transient,
            status: Some(502),
            excerpt: None,
            retry_after_ms: None,
        },
        stream_steps: Vec::new(),
    }]);

    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .policy(LlmFallbackPolicy {
            max_attempts_per_route: 2,
            base_backoff_ms: 500,
            max_backoff_ms: 500,
            ..Default::default()
        })
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    // Attempt 1 fails at t=10ms, then sleeps 500ms backoff; drop at t=100ms during backoff!
    {
        let mut fut = Box::pin(driver.complete(LlmRequest::default()));
        let res = tokio::time::timeout(Duration::from_millis(100), &mut fut).await;
        assert!(res.is_err());
        drop(fut);
    }

    let events = observer.events();
    assert_started_completed_pairing(&events);
    assert!(events
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::AttemptFailed { attempt: 1, .. })));
    // AttemptCancelled must NOT attribute stale attempt: Some(1) because attempt 1 already failed.
    assert!(events.iter().any(|e| matches!(
        e.kind,
        ExecutionEventKind::AttemptCancelled { attempt: None, .. }
    )));
}

#[tokio::test(start_paused = true)]
async fn pre_cancelled_stream_error_is_invariant_and_suppressed_primary_marks_fallback() {
    // 1. Pre-cancelled stream error message is identical with and without observer.
    let mut cancelled = LlmRequest::default();
    cancelled.metadata.cancellation = Some(LlmCancellation {
        reason: Some("custom reason".to_string()),
    });

    let no_obs = ReliableLlmDriverBuilder::new(ScriptedFactory::default())
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .build()
        .unwrap();
    let err_without = no_obs
        .stream(cancelled.clone())
        .next()
        .await
        .unwrap()
        .unwrap_err();

    let observer = Arc::new(RecordingExecutionEventSink::default());
    let with_obs = ReliableLlmDriverBuilder::new(ScriptedFactory::default())
        .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
        .execution_observer(observer.clone())
        .build()
        .unwrap();
    let err_with = with_obs
        .stream(cancelled)
        .next()
        .await
        .unwrap()
        .unwrap_err();

    assert_eq!(err_without.to_string(), err_with.to_string());
    assert!(observer.events().iter().any(|e| matches!(
        &e.kind,
        ExecutionEventKind::AttemptCancelled {
            reason: Some(r),
            ..
        } if r == "custom reason"
    )));

    // 2. When route 0 is pre-suppressed, route 1 is reported as RouteSelectionKind::Fallback.
    observer.clear();
    let suppress = Arc::new(ProfileSuppressRegistry::default());
    suppress.suppress_manual("primary").await;
    let driver = ReliableLlmDriverBuilder::new(ScriptedFactory::from_plans(vec![ScriptedDriver {
        complete_plan: CompletePlan::Ok {
            delay_ms: 0,
            usage: None,
            finish_reason: Some(LlmFinishReason::Stop),
        },
        stream_steps: Vec::new(),
    }]))
    .routes(vec![
        LlmRoute::new("primary", "openai", "gpt-4o-mini"),
        LlmRoute::new("backup", "anthropic", "claude-3-5-sonnet"),
    ])
    .suppress_registry(suppress)
    .execution_observer(observer.clone())
    .build()
    .unwrap();

    driver.complete(LlmRequest::default()).await.unwrap();
    assert!(matches!(
        &observer.events()[1].kind,
        ExecutionEventKind::RouteSelected {
            route_id,
            selection_reason: RouteSelectionKind::Fallback,
            ..
        } if route_id == "backup"
    ));
}

#[tokio::test(start_paused = true)]
async fn required_audit_mid_execution_releases_permits_and_half_open_probes() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FailOnSequenceSink {
        fail_at: usize,
        seen: AtomicUsize,
    }
    impl ExecutionEventSink for FailOnSequenceSink {
        fn emit(&self, _event: ExecutionEvent) -> Result<(), ObserveError> {
            let n = self.seen.fetch_add(1, Ordering::AcqRel) + 1;
            if n == self.fail_at {
                Err(ObserveError::Custom {
                    message: format!("audit failure at event #{n}"),
                })
            } else {
                Ok(())
            }
        }
    }

    // Test failing at event #2 (RouteSelected), #3 (AttemptStarted), #4 (AttemptCompleted)
    // while holding both a semaphore permit (max_concurrent_requests=1) and a half-open probe!
    for fail_at in [2usize, 3, 4] {
        let suppress = Arc::new(ProfileSuppressRegistry::default());
        suppress
            .suppress("primary", Duration::from_millis(100))
            .await;
        tokio::time::advance(Duration::from_millis(150)).await;

        let sink = Arc::new(FailOnSequenceSink {
            fail_at,
            seen: AtomicUsize::new(0),
        });
        let factory = ScriptedFactory::from_plans(vec![
            ScriptedDriver {
                complete_plan: CompletePlan::Ok {
                    delay_ms: 0,
                    usage: None,
                    finish_reason: Some(LlmFinishReason::Stop),
                },
                stream_steps: Vec::new(),
            },
            ScriptedDriver {
                complete_plan: CompletePlan::Ok {
                    delay_ms: 0,
                    usage: None,
                    finish_reason: Some(LlmFinishReason::Stop),
                },
                stream_steps: Vec::new(),
            },
        ]);

        let driver = ReliableLlmDriverBuilder::new(factory)
            .routes(vec![LlmRoute::new("primary", "openai", "gpt-4o-mini")])
            .suppress_registry(suppress)
            .half_open_probe(true)
            .max_concurrent_requests(1)
            .execution_observer(sink)
            .observer_mode(ObserverMode::RequiredAudit)
            .build()
            .unwrap();

        let err = driver.complete(LlmRequest::default()).await.unwrap_err();
        assert_eq!(err.failure_kind(), Some(&LlmFailureKind::NonRetryable));

        // Permit AND half-open probe MUST have been released so a follow-up call succeeds!
        driver.complete(LlmRequest::default()).await.unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn fallback_stream_ttft_invalid_timeout_all_suppressed_and_early_eof_paths() {
    let observer = Arc::new(RecordingExecutionEventSink::default());

    // 1. Pre-visible fallback stream: Route 1 fails after 50ms, Route 2 emits FirstToken after 70ms ->
    // end-to-end ttft_ms == 120ms while Route 2 AttemptCompleted latency_ms == 100ms.
    let factory = ScriptedFactory::from_plans(vec![
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: vec![
                StreamStep::SleepMs(50),
                StreamStep::Err(LlmFailureKind::Transient),
            ],
        },
        ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: vec![
                StreamStep::SleepMs(70),
                StreamStep::Event(LlmStreamEvent::TextDelta("ok".to_string())),
                StreamStep::SleepMs(30),
                StreamStep::Event(LlmStreamEvent::MessageEnd {
                    finish_reason: Some(LlmFinishReason::Stop),
                }),
            ],
        },
    ]);
    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![
            LlmRoute::new("r1", "openai", "m1"),
            LlmRoute::new("r2", "anthropic", "m2"),
        ])
        .policy(LlmFallbackPolicy {
            max_attempts_per_route: 1,
            ..Default::default()
        })
        .execution_observer(observer.clone())
        .build()
        .unwrap();

    let items: Vec<_> = driver.stream(LlmRequest::default()).collect().await;
    assert!(items.iter().all(Result::is_ok));
    let events = observer.events();
    assert_started_completed_pairing(&events);
    assert!(events
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::FirstToken { ttft_ms: 120, .. })));
    assert!(events.iter().any(|e| matches!(
        e.kind,
        ExecutionEventKind::AttemptCompleted {
            latency_ms: 100,
            ..
        }
    )));
    assert!(matches!(
        events.last().unwrap().kind,
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::Succeeded,
            total_latency_ms: 150,
            ttft_ms: Some(120),
            total_attempts: 2,
            ..
        }
    ));

    // 2. Invalid total_timeout_ms == Some(0) on complete() and stream() still pairs Started/Completed.
    let mut bad_timeout = LlmRequest::default();
    bad_timeout.metadata.total_timeout_ms = Some(0);
    observer.clear();
    assert!(matches!(
        driver.complete(bad_timeout.clone()).await,
        Err(LlmError::Unsupported { .. })
    ));
    assert_started_completed_pairing(&observer.events());

    observer.clear();
    assert!(matches!(
        driver.stream(bad_timeout).next().await,
        Some(Err(LlmError::Unsupported { .. }))
    ));
    assert_started_completed_pairing(&observer.events());

    // 3. All routes suppressed emits Started -> ExecutionCompleted(Failed, UnsupportedFeature).
    observer.clear();
    let suppress = Arc::new(ProfileSuppressRegistry::default());
    suppress.suppress_manual("only").await;
    let suppressed_driver = ReliableLlmDriverBuilder::new(ScriptedFactory::default())
        .routes(vec![LlmRoute::new("only", "openai", "m1")])
        .suppress_registry(suppress)
        .execution_observer(observer.clone())
        .build()
        .unwrap();
    assert!(matches!(
        suppressed_driver.complete(LlmRequest::default()).await,
        Err(LlmError::Unsupported { .. })
    ));
    assert_started_completed_pairing(&observer.events());

    // 4. Stream early EOF without MessageEnd (post-visible) emits AttemptFailed + ExecutionCompleted(Failed).
    observer.clear();
    let eof_driver =
        ReliableLlmDriverBuilder::new(ScriptedFactory::from_plans(vec![ScriptedDriver {
            complete_plan: CompletePlan::PendingForever,
            stream_steps: vec![StreamStep::Event(LlmStreamEvent::TextDelta(
                "truncated".to_string(),
            ))],
        }]))
        .routes(vec![LlmRoute::new("primary", "openai", "m1")])
        .execution_observer(observer.clone())
        .build()
        .unwrap();
    let items: Vec<_> = eof_driver.stream(LlmRequest::default()).collect().await;
    assert_eq!(items.len(), 2);
    assert!(items[1].is_err());
    assert_started_completed_pairing(&observer.events());
    assert!(observer
        .events()
        .iter()
        .any(|e| matches!(e.kind, ExecutionEventKind::AttemptFailed { .. })));
}
