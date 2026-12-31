use std::sync::Arc;

use taiyi_llm_core::LlmFailureKind;
use taiyi_llm_observe::{
    decode_events_jsonl, emit_with_mode, BoundedChannelEventSink, ExecutionEvent,
    ExecutionEventKind, ExecutionEventSink, FanoutExecutionEventSink, NoopExecutionEventSink,
    ObserveError, ObserverMode, RecordingExecutionEventSink, MAX_CHANNEL_CAPACITY,
    MAX_REASON_CHARS,
};

fn sample_event(seq: u64) -> ExecutionEvent {
    ExecutionEvent::new(
        seq,
        1_700_000_000_000 + seq,
        "exec-sink-test",
        ExecutionEventKind::ExecutionStarted {
            streaming: false,
            route_count: 1,
            max_attempts_per_route: 1,
        },
    )
}

#[test]
fn bounded_channel_sink_validates_capacity_drops_when_full_and_handles_closed_receiver() {
    assert!(matches!(
        BoundedChannelEventSink::new(0),
        Err(ObserveError::InvalidCapacity { capacity: 0, .. })
    ));
    assert!(matches!(
        BoundedChannelEventSink::new(MAX_CHANNEL_CAPACITY + 1),
        Err(ObserveError::InvalidCapacity { .. })
    ));

    let (sink, mut rx) = BoundedChannelEventSink::new(2).unwrap();
    assert_eq!(sink.capacity(), 2);
    assert_eq!(sink.dropped_count(), 0);

    sink.emit(sample_event(1)).unwrap();
    sink.emit(sample_event(2)).unwrap();
    assert_eq!(
        sink.emit(sample_event(3)),
        Err(ObserveError::SinkFull { dropped_total: 1 })
    );
    assert_eq!(
        sink.emit(sample_event(4)),
        Err(ObserveError::SinkFull { dropped_total: 2 })
    );
    assert_eq!(sink.dropped_count(), 2);

    assert_eq!(rx.try_recv().unwrap().sequence, 1);
    assert_eq!(rx.try_recv().unwrap().sequence, 2);
    drop(rx);

    assert_eq!(sink.emit(sample_event(5)), Err(ObserveError::SinkClosed));
    assert_eq!(sink.dropped_count(), 3);
}

#[tokio::test]
async fn bounded_channel_sink_concurrent_emit_accounts_for_every_event() {
    let (sink, mut rx) = BoundedChannelEventSink::new(16).unwrap();
    let sink = Arc::new(sink);
    let total_sent = 4 * 50u64;

    let mut handles = Vec::new();
    for worker in 0..4u64 {
        let sink = Arc::clone(&sink);
        handles.push(tokio::spawn(async move {
            for i in 0..50u64 {
                let _ = sink.emit(sample_event(worker * 100 + i));
            }
        }));
    }
    for handle in handles {
        handle.await.unwrap();
    }

    let mut received = 0u64;
    while rx.try_recv().is_ok() {
        received += 1;
    }
    assert_eq!(received + sink.dropped_count(), total_sent);
}

#[test]
fn recording_sink_enforces_capacity_bounds_and_exports_jsonl() {
    assert!(matches!(
        RecordingExecutionEventSink::with_capacity(0),
        Err(ObserveError::InvalidCapacity { capacity: 0, .. })
    ));
    assert!(matches!(
        RecordingExecutionEventSink::with_capacity(MAX_CHANNEL_CAPACITY + 1),
        Err(ObserveError::InvalidCapacity { .. })
    ));
    let recorder = RecordingExecutionEventSink::with_capacity(2).unwrap();
    recorder.emit(sample_event(1)).unwrap();
    recorder.emit(sample_event(2)).unwrap();
    assert_eq!(
        recorder.emit(sample_event(3)),
        Err(ObserveError::SinkFull { dropped_total: 1 })
    );
    assert_eq!(recorder.events().len(), 2);
    assert_eq!(recorder.dropped_count(), 1);

    let jsonl = recorder.to_jsonl().unwrap();
    let decoded = decode_events_jsonl(&jsonl).unwrap();
    assert_eq!(decoded.len(), 2);

    recorder.clear();
    assert!(recorder.events().is_empty());
    assert_eq!(recorder.dropped_count(), 0);
}

#[test]
fn fanout_sink_handles_empty_multiple_failures_debug_and_sanitized_required_audit_errors() {
    struct FailWithSecretSink(&'static str);
    impl ExecutionEventSink for FailWithSecretSink {
        fn emit(&self, _event: ExecutionEvent) -> Result<(), ObserveError> {
            Err(ObserveError::Custom {
                message: format!(
                    "{} https://audit.invalid?key=secret_audit_key Bearer sk-audit-secret {}",
                    self.0,
                    "x".repeat(500)
                ),
            })
        }
    }

    // Empty fanout is a clean no-op and implements Debug.
    let empty_fanout = FanoutExecutionEventSink::new(Vec::new());
    assert!(format!("{empty_fanout:?}").contains("sink_count: 0"));
    empty_fanout.emit(sample_event(0)).unwrap();

    // Multiple failing sinks: returns FIRST error while still delivering to all remaining sinks.
    let recorder = Arc::new(RecordingExecutionEventSink::default());
    let fanout = FanoutExecutionEventSink::new(vec![
        Arc::new(FailWithSecretSink("first_sink_err")),
        Arc::new(FailWithSecretSink("second_sink_err")),
        Arc::new(NoopExecutionEventSink),
        Arc::clone(&recorder) as Arc<dyn ExecutionEventSink>,
    ]);

    // BestEffort swallows sink error while still delivering to healthy downstream sinks.
    emit_with_mode(&fanout, ObserverMode::BestEffort, sample_event(1)).unwrap();
    assert_eq!(recorder.events().len(), 1);

    // RequiredAudit propagates first sink error, sanitized and bounded (no secret echo!).
    let err = emit_with_mode(&fanout, ObserverMode::RequiredAudit, sample_event(2)).unwrap_err();
    let provider = err.as_provider().expect("provider error");
    assert_eq!(provider.kind, LlmFailureKind::NonRetryable);
    let excerpt = provider.body_excerpt.as_deref().expect("body_excerpt");
    assert!(excerpt.contains("first_sink_err"), "{excerpt}");
    assert!(!excerpt.contains("second_sink_err"), "{excerpt}");
    assert!(!excerpt.contains("secret_audit_key"), "{excerpt}");
    assert!(!excerpt.contains("sk-audit-secret"), "{excerpt}");
    assert!(excerpt.chars().count() <= MAX_REASON_CHARS);
    assert_eq!(recorder.events().len(), 2);
}

#[cfg(feature = "tracing")]
#[test]
fn tracing_sink_emits_all_eleven_event_kinds_without_error() {
    use taiyi_llm_core::{LlmFinishReason, LlmUsage, LlmUsageSource};
    use taiyi_llm_observe::{
        AdvisoryCostSummary, ExecutionOutcome, ExecutionPolicyMetadata, RouteSelectionKind,
    };
    let sink = taiyi_llm_observe::TracingExecutionEventSink;
    let usage = LlmUsage {
        input_tokens: Some(100),
        output_tokens: Some(50),
        total_tokens: Some(150),
        cached_input_tokens: Some(40),
        cache_creation_input_tokens: Some(10),
        reasoning_tokens: Some(20),
        source: Some(LlmUsageSource::ProviderReported),
    };
    let cost = AdvisoryCostSummary {
        total_cost_microunits: 99,
        currency: "USD".to_string(),
        effective_date: "2026-12-31".to_string(),
        ..Default::default()
    };
    let policy = ExecutionPolicyMetadata {
        policy_id: "default".to_string(),
        policy_version: "v1".to_string(),
        decision_digest: Some("digest-1".to_string()),
    };

    let kinds = vec![
        ExecutionEventKind::ExecutionStarted {
            streaming: true,
            route_count: 2,
            max_attempts_per_route: 2,
        },
        ExecutionEventKind::RouteSelected {
            route_id: "r1".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            selection_reason: RouteSelectionKind::Primary,
        },
        ExecutionEventKind::AttemptStarted {
            route_id: "r1".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            attempt: 1,
            credential_rotated: false,
        },
        ExecutionEventKind::FirstToken {
            route_id: "r1".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            attempt: 1,
            ttft_ms: 45,
        },
        ExecutionEventKind::AttemptCompleted {
            route_id: "r1".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            attempt: 1,
            latency_ms: 200,
            finish_reason: Some(LlmFinishReason::Stop),
            usage: Some(usage.clone()),
            advisory_cost: Some(cost.clone()),
        },
        ExecutionEventKind::AttemptFailed {
            route_id: "r1".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            attempt: 1,
            latency_ms: 15,
            failure_kind: LlmFailureKind::Transient,
            status: Some(502),
            retry_after_ms: None,
            diagnostic_code: Some("bad_gateway".to_string()),
            stream_phase: Some("before_first_visible_event".to_string()),
            credential_rotated: false,
        },
        ExecutionEventKind::AttemptCancelled {
            route_id: Some("r1".to_string()),
            provider_id: Some("openai".to_string()),
            model: Some("gpt-4o-mini".to_string()),
            attempt: Some(1),
            latency_ms: 30,
            reason: Some("dropped".to_string()),
        },
        ExecutionEventKind::CredentialCooled {
            route_id: "r1".to_string(),
            provider_id: "openai".to_string(),
            cooldown_ms: 5_000,
            failure_kind: LlmFailureKind::AuthRejected,
        },
        ExecutionEventKind::AdmissionRejected {
            max_concurrent_requests: 4,
        },
        ExecutionEventKind::DeadlineExceeded {
            timeout_ms: 1_000,
            elapsed_ms: 1_001,
            stream_phase: Some("after_visible_event".to_string()),
        },
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::Succeeded,
            total_latency_ms: 200,
            ttft_ms: Some(45),
            total_attempts: 1,
            final_route_id: Some("r1".to_string()),
            final_provider_id: Some("openai".to_string()),
            final_model: Some("gpt-4o-mini".to_string()),
            finish_reason: Some(LlmFinishReason::Stop),
            usage: Some(usage),
            advisory_cost: Some(cost),
            failure_kind: None,
        },
    ];

    for (idx, kind) in kinds.into_iter().enumerate() {
        let mut event = ExecutionEvent::new(idx as u64 + 1, 1_700_000_000_000, "exec-trace", kind);
        event.policy = Some(policy.clone());
        sink.emit(event).unwrap();
    }
}
