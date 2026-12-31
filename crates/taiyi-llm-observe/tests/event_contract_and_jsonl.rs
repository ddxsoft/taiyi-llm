use std::collections::{BTreeMap, BTreeSet};

use taiyi_llm_core::{LlmFailureKind, LlmFinishReason, LlmUsage, LlmUsageSource};
use taiyi_llm_observe::{
    decode_events_jsonl, encode_events_jsonl, generate_execution_id, AdvisoryCostEstimator,
    AdvisoryCostSummary, ExecutionEvent, ExecutionEventKind, ExecutionOutcome,
    ExecutionPolicyMetadata, ObserveError, RouteSelectionKind, EXECUTION_EVENT_SCHEMA_VERSION,
};

fn all_eleven_events() -> Vec<ExecutionEvent> {
    let usage = LlmUsage {
        input_tokens: Some(1_000),
        output_tokens: Some(250),
        total_tokens: Some(1_250),
        cached_input_tokens: Some(600),
        cache_creation_input_tokens: Some(100),
        reasoning_tokens: Some(50),
        source: Some(LlmUsageSource::ProviderReported),
    };
    let cost = AdvisoryCostSummary {
        input_cost_microunits: 900,
        cached_input_cost_microunits: 180,
        cache_creation_input_cost_microunits: 375,
        output_cost_microunits: 3_000,
        reasoning_cost_microunits: 1_000,
        total_cost_microunits: 5_455,
        currency: "USD".to_string(),
        effective_date: "2026-12-31".to_string(),
        source_label: Some("static-catalog".to_string()),
    };
    let policy = ExecutionPolicyMetadata {
        policy_id: "default-fallback".to_string(),
        policy_version: "v1".to_string(),
        decision_digest: Some("sha256:abcd1234".to_string()),
    };
    let mut tags = BTreeMap::new();
    tags.insert("task_class".to_string(), "json_decision".to_string());

    let kinds = vec![
        ExecutionEventKind::ExecutionStarted {
            streaming: true,
            route_count: 2,
            max_attempts_per_route: 2,
        },
        ExecutionEventKind::RouteSelected {
            route_id: "primary".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            selection_reason: RouteSelectionKind::Primary,
        },
        ExecutionEventKind::AttemptStarted {
            route_id: "primary".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            attempt: 1,
            credential_rotated: false,
        },
        ExecutionEventKind::FirstToken {
            route_id: "primary".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            attempt: 1,
            ttft_ms: 120,
        },
        ExecutionEventKind::AttemptCompleted {
            route_id: "primary".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            attempt: 1,
            latency_ms: 480,
            finish_reason: Some(LlmFinishReason::Stop),
            usage: Some(usage.clone()),
            advisory_cost: Some(cost.clone()),
        },
        ExecutionEventKind::AttemptFailed {
            route_id: "primary".to_string(),
            provider_id: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            attempt: 1,
            latency_ms: 55,
            failure_kind: LlmFailureKind::RateLimited {
                retry_after_ms: Some(2_000),
            },
            status: Some(429),
            retry_after_ms: Some(2_000),
            diagnostic_code: Some("rate_limit_exceeded".to_string()),
            stream_phase: Some("before_first_visible_event".to_string()),
            credential_rotated: true,
        },
        ExecutionEventKind::AttemptCancelled {
            route_id: Some("primary".to_string()),
            provider_id: Some("openai".to_string()),
            model: Some("gpt-4o-mini".to_string()),
            attempt: Some(1),
            latency_ms: 90,
            reason: Some("stream dropped by consumer".to_string()),
        },
        ExecutionEventKind::CredentialCooled {
            route_id: "primary".to_string(),
            provider_id: "openai".to_string(),
            cooldown_ms: 30_000,
            failure_kind: LlmFailureKind::RateLimited {
                retry_after_ms: Some(2_000),
            },
        },
        ExecutionEventKind::AdmissionRejected {
            max_concurrent_requests: 8,
        },
        ExecutionEventKind::DeadlineExceeded {
            timeout_ms: 15_000,
            elapsed_ms: 15_001,
            stream_phase: Some("after_visible_event".to_string()),
        },
        ExecutionEventKind::ExecutionCompleted {
            outcome: ExecutionOutcome::Succeeded,
            total_latency_ms: 480,
            ttft_ms: Some(120),
            total_attempts: 1,
            final_route_id: Some("primary".to_string()),
            final_provider_id: Some("openai".to_string()),
            final_model: Some("gpt-4o-mini".to_string()),
            finish_reason: Some(LlmFinishReason::Stop),
            usage: Some(usage),
            advisory_cost: Some(cost),
            failure_kind: None,
        },
    ];

    kinds
        .into_iter()
        .enumerate()
        .map(|(idx, kind)| {
            let mut event = ExecutionEvent::new(
                idx as u64 + 1,
                1_700_000_000_000 + idx as u64,
                "exec-1",
                kind,
            );
            event.parent_execution_id = Some("exec-0".to_string());
            event.request_id = Some("req-1".to_string());
            event.policy = Some(policy.clone());
            event.tags = tags.clone();
            event
        })
        .collect()
}

#[test]
fn all_eleven_lifecycle_events_roundtrip_via_json_and_jsonl() {
    let events = all_eleven_events();
    let expected_types = [
        "execution_started",
        "route_selected",
        "attempt_started",
        "first_token",
        "attempt_completed",
        "attempt_failed",
        "attempt_cancelled",
        "credential_cooled",
        "admission_rejected",
        "deadline_exceeded",
        "execution_completed",
    ];
    for (event, expected_type) in events.iter().zip(expected_types) {
        assert_eq!(event.schema_version, EXECUTION_EVENT_SCHEMA_VERSION);
        assert_eq!(event.event_type(), expected_type);
        let value = serde_json::to_value(event).unwrap();
        assert_eq!(value["kind"]["type"], expected_type);
    }

    let jsonl = encode_events_jsonl(&events).unwrap();
    let padded = format!("\n{jsonl}\n   \n");
    let restored = decode_events_jsonl(&padded).unwrap();
    assert_eq!(restored, events);
}

#[test]
fn jsonl_decoder_and_encoder_enforce_schema_version_empty_input_and_bounds() {
    // Empty and whitespace-only JSONL decodes cleanly to empty vec.
    assert!(decode_events_jsonl("").unwrap().is_empty());
    assert!(decode_events_jsonl("  \n\t\r\n ").unwrap().is_empty());

    let malformed = "{not-valid-json sk-secret-token}\n";
    let err = decode_events_jsonl(malformed).unwrap_err();
    assert!(matches!(err, ObserveError::Codec { .. }));
    assert!(!err.to_string().contains("sk-secret-token"));

    // Reject both schema_version == 0 and unsupported version (99) in both encode and decode.
    for bad_version in [0u16, 99u16] {
        let mut wrong_version = all_eleven_events().remove(0);
        wrong_version.schema_version = bad_version;

        let enc_err = encode_events_jsonl(&[wrong_version.clone()]).unwrap_err();
        assert!(matches!(
            enc_err,
            ObserveError::Codec { ref message }
                if message.contains(&format!("schema_version {bad_version}"))
        ));

        let line = serde_json::to_string(&wrong_version).unwrap();
        let dec_err = decode_events_jsonl(&line).unwrap_err();
        assert!(matches!(
            dec_err,
            ObserveError::Codec { ref message }
                if message.contains(&format!("schema_version {bad_version}"))
        ));
    }

    // Oversized JSONL input is rejected before parsing.
    let oversized = " ".repeat(taiyi_llm_observe::MAX_JSONL_BYTES + 1);
    assert!(matches!(
        decode_events_jsonl(&oversized),
        Err(ObserveError::Codec { .. })
    ));
}

#[test]
fn generate_execution_id_produces_unique_identifiers() {
    let mut ids = BTreeSet::new();
    for _ in 0..100 {
        let id = generate_execution_id();
        assert!(id.starts_with("exec-"));
        assert!(ids.insert(id));
    }
}

#[test]
fn advisory_cost_estimator_trait_is_object_safe() {
    struct FixedEstimator;
    impl AdvisoryCostEstimator for FixedEstimator {
        fn estimate(
            &self,
            _provider_id: &str,
            _model: &str,
            usage: &LlmUsage,
        ) -> Option<AdvisoryCostSummary> {
            let total = u64::from(usage.total_tokens?);
            Some(AdvisoryCostSummary {
                total_cost_microunits: total,
                currency: "USD".to_string(),
                effective_date: "2026-12-31".to_string(),
                ..Default::default()
            })
        }
    }

    let estimator: &dyn AdvisoryCostEstimator = &FixedEstimator;
    let summary = estimator
        .estimate(
            "openai",
            "gpt-4o-mini",
            &LlmUsage {
                total_tokens: Some(42),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(summary.total_cost_microunits, 42);
}
