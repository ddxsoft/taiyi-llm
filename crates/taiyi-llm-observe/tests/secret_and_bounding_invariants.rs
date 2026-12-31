use std::collections::BTreeMap;

use taiyi_llm_core::{LlmFailureKind, LlmFinishReason};
use taiyi_llm_observe::{
    decode_events_jsonl, encode_events_jsonl, redact_secrets_text, sanitize_diagnostic_code,
    sanitize_event, AdvisoryCostSummary, ExecutionEvent, ExecutionEventKind, ExecutionOutcome,
    ExecutionPolicyMetadata, RouteSelectionKind, MAX_EVENT_TAGS, MAX_ID_CHARS, MAX_REASON_CHARS,
    MAX_TAG_VALUE_CHARS,
};

#[test]
fn redacts_secret_prefixes_headers_queries_and_bearer_idempotently() {
    let input = concat!(
        "task-123 primary_key=1 prompt_tokens=5 token count: 5 ",
        "sk-live-abc123 SK-UPPER-999 gsk_groq777 xai-elon888 ",
        "AIzaSyTestKey123 hf_hugging456 ghp_github789 AKIAIOSFODNN7EXAMPLE ",
        "https://api.example.com/v1?key=raw_gemini_key&alt=sse ",
        "https://api.example.com?sk-query-secret&api_key=raw_api_key#hf_hash_secret ",
        "Authorization: Basic dXNlcjpwYXNz ",
        "authorization: ApiKey raw_apikey_hdr ",
        "x-api-key: raw_anthropic_key ",
        "x-goog-api-key: raw_google_hdr ",
        "{\"auth\":\"Bearer tok_secret_1\"} ",
        "{\\\"x-api-key\\\":\\\"escaped_secret_2\\\",\\\"auth\\\":\\\"Bearer escaped_tok_3\\\"} ",
        "bearer\u{00A0}nbsp_tok_4 Bearer sk-nested-bearer ",
        "中文sk-cjk-adjacent_secret"
    );
    let redacted = redact_secrets_text(input);

    // Benign text & URL trailing query parameters must stay intact.
    assert!(redacted.contains("task-123"), "{redacted}");
    assert!(redacted.contains("primary_key=1"), "{redacted}");
    assert!(redacted.contains("prompt_tokens=5"), "{redacted}");
    assert!(redacted.contains("token count: 5"), "{redacted}");
    assert!(redacted.contains("&alt=sse"), "{redacted}");

    for secret in [
        "sk-live-abc123",
        "SK-UPPER-999",
        "gsk_groq777",
        "xai-elon888",
        "AIzaSyTestKey123",
        "hf_hugging456",
        "ghp_github789",
        "AKIAIOSFODNN7EXAMPLE",
        "raw_gemini_key",
        "sk-query-secret",
        "raw_api_key",
        "hf_hash_secret",
        "dXNlcjpwYXNz",
        "raw_apikey_hdr",
        "raw_anthropic_key",
        "raw_google_hdr",
        "tok_secret_1",
        "escaped_secret_2",
        "escaped_tok_3",
        "nbsp_tok_4",
        "sk-nested-bearer",
    ] {
        assert!(
            !redacted.contains(secret),
            "secret {secret} leaked in {redacted}"
        );
    }

    // Exact idempotency: no trailing extra brackets (`[REDACTED]]`) across repeated passes.
    assert_eq!(redact_secrets_text("Bearer sk-secret"), "Bearer [REDACTED]");
    assert_eq!(
        redact_secrets_text("Bearer [REDACTED]"),
        "Bearer [REDACTED]"
    );
    assert_eq!(
        redact_secrets_text("x-api-key: raw_secret"),
        "x-api-key: [REDACTED]"
    );
    assert_eq!(
        redact_secrets_text(&redacted),
        redacted,
        "redact_secrets_text must be strictly idempotent"
    );
}

#[test]
fn sanitize_event_blocks_separator_bypass_keys_caps_tags_and_is_idempotent_across_jsonl() {
    let mut tags = BTreeMap::new();
    for forbidden in [
        "api_key",
        "api-key",
        "api.key",
        "openai-api-key",
        "x.api.key",
        "authorization",
        "bearer",
        "secret",
        "custom_secret_flag",
        "access_token",
        "private-key",
        "access.key",
        "session.cookie",
        "auth-header",
        "prompt",
        "response",
        "user_id",
        "user-id",
        "tenant-id",
        "account.id",
        "billing-account",
        "raw-chunk",
        "trust",
        "readiness",
        "tui",
        "UPPER_INVALID",
        "bad space",
    ] {
        tags.insert(forbidden.to_string(), "should-not-appear".to_string());
    }
    for idx in 0..(MAX_EVENT_TAGS + 5) {
        let val = if idx == 0 {
            "Bearer sk-secret-tag-value".to_string()
        } else if idx == 1 {
            "中文多字节安全截断测试😀".repeat(20)
        } else {
            format!("val-{idx}")
        };
        tags.insert(format!("k_{idx:02}"), val);
    }

    let mut event = ExecutionEvent::new(
        1,
        1_700_000_000_000,
        format!("exec-{}", "x".repeat(300)),
        ExecutionEventKind::AttemptCancelled {
            route_id: Some("primary".to_string()),
            provider_id: Some("openai".to_string()),
            model: Some("gpt-4o-mini".to_string()),
            attempt: Some(1),
            latency_ms: 42,
            reason: Some(format!(
                "cancelled with sk-reason-secret and {}",
                "界".repeat(200)
            )),
        },
    );
    event.request_id = Some("req Bearer secret_req_tok".to_string());
    event.policy = Some(ExecutionPolicyMetadata {
        policy_id: "pol".to_string(),
        policy_version: "v1".to_string(),
        decision_digest: Some("sk-digest-secret".to_string()),
    });
    event.tags = tags;

    let sanitized = sanitize_event(event);
    assert_eq!(sanitized.execution_id.chars().count(), MAX_ID_CHARS);
    assert_eq!(sanitized.tags.len(), MAX_EVENT_TAGS);
    for forbidden in [
        "api_key",
        "api-key",
        "api.key",
        "openai-api-key",
        "x.api.key",
        "user-id",
        "tenant-id",
        "account.id",
        "billing-account",
        "raw-chunk",
        "private-key",
        "access.key",
        "session.cookie",
        "auth-header",
        "secret",
        "trust",
        "prompt",
        "UPPER_INVALID",
    ] {
        assert!(
            !sanitized.tags.contains_key(forbidden),
            "leaked key {forbidden}"
        );
    }
    assert_eq!(sanitized.tags["k_00"], "Bearer [REDACTED]");
    assert_eq!(sanitized.tags["k_01"].chars().count(), MAX_TAG_VALUE_CHARS);

    // Idempotency across repeated sanitize_event and JSONL encode -> decode roundtrip.
    assert_eq!(sanitize_event(sanitized.clone()), sanitized);
    let jsonl = encode_events_jsonl(std::slice::from_ref(&sanitized)).unwrap();
    let decoded = decode_events_jsonl(&jsonl).unwrap();
    assert_eq!(decoded, vec![sanitized.clone()]);

    let serialized = serde_json::to_string(&sanitized).unwrap();
    for secret in [
        "sk-secret-tag-value",
        "sk-reason-secret",
        "secret_req_tok",
        "sk-digest-secret",
    ] {
        assert!(
            !serialized.contains(secret),
            "leaked {secret} in {serialized}"
        );
    }
    if let ExecutionEventKind::AttemptCancelled { reason, .. } = sanitized.kind {
        assert!(reason.unwrap().chars().count() <= MAX_REASON_CHARS);
    } else {
        panic!("expected AttemptCancelled");
    }
}

#[test]
fn sanitize_diagnostic_code_and_all_remaining_event_kinds_enforce_invariants() {
    assert_eq!(
        sanitize_diagnostic_code(Some("rate_limit_exceeded")),
        Some("rate_limit_exceeded".to_string())
    );
    assert_eq!(sanitize_diagnostic_code(Some("sk-secret-123")), None);
    assert_eq!(sanitize_diagnostic_code(Some("x-api-key:raw_secret")), None);
    assert_eq!(
        sanitize_diagnostic_code(Some("authorization:raw_secret")),
        None
    );
    assert_eq!(sanitize_diagnostic_code(Some("invalid with spaces")), None);
    assert_eq!(sanitize_diagnostic_code(Some("   ")), None);

    let long_code = "e".repeat(100);
    assert_eq!(
        sanitize_diagnostic_code(Some(&long_code)).unwrap().len(),
        64
    );

    let events = vec![
        ExecutionEvent::new(
            1,
            100,
            "exec",
            ExecutionEventKind::RouteSelected {
                route_id: "r sk-leak1".to_string(),
                provider_id: "p Bearer leak2".to_string(),
                model: "m ?key=leak3".to_string(),
                selection_reason: RouteSelectionKind::Fallback,
            },
        ),
        ExecutionEvent::new(
            2,
            101,
            "exec",
            ExecutionEventKind::AttemptStarted {
                route_id: "r sk-leak4".to_string(),
                provider_id: "p".to_string(),
                model: "m".to_string(),
                attempt: 1,
                credential_rotated: false,
            },
        ),
        ExecutionEvent::new(
            3,
            102,
            "exec",
            ExecutionEventKind::FirstToken {
                route_id: "r".to_string(),
                provider_id: "p".to_string(),
                model: "m x-api-key:leak5".to_string(),
                attempt: 1,
                ttft_ms: 12,
            },
        ),
        ExecutionEvent::new(
            4,
            103,
            "exec",
            ExecutionEventKind::AttemptCompleted {
                route_id: "r".to_string(),
                provider_id: "p".to_string(),
                model: "m".to_string(),
                attempt: 1,
                latency_ms: 20,
                finish_reason: Some(LlmFinishReason::Other("other sk-leak6".to_string())),
                usage: None,
                advisory_cost: Some(AdvisoryCostSummary {
                    currency: "USD".to_string(),
                    effective_date: "2026-12-31".to_string(),
                    source_label: Some("Bearer leak7".to_string()),
                    ..Default::default()
                }),
            },
        ),
        ExecutionEvent::new(
            5,
            104,
            "exec",
            ExecutionEventKind::AttemptFailed {
                route_id: "r".to_string(),
                provider_id: "p".to_string(),
                model: "m".to_string(),
                attempt: 1,
                latency_ms: 15,
                failure_kind: LlmFailureKind::Transient,
                status: Some(500),
                retry_after_ms: None,
                diagnostic_code: Some("x-api-key:leak8".to_string()),
                stream_phase: Some("phase Bearer leak9".to_string()),
                credential_rotated: false,
            },
        ),
        ExecutionEvent::new(
            6,
            105,
            "exec",
            ExecutionEventKind::CredentialCooled {
                route_id: "r".to_string(),
                provider_id: "p sk-leak10".to_string(),
                cooldown_ms: 1_000,
                failure_kind: LlmFailureKind::AuthRejected,
            },
        ),
        ExecutionEvent::new(
            7,
            106,
            "exec",
            ExecutionEventKind::DeadlineExceeded {
                timeout_ms: 500,
                elapsed_ms: 501,
                stream_phase: Some("phase sk-leak11".to_string()),
            },
        ),
        ExecutionEvent::new(
            8,
            107,
            "exec",
            ExecutionEventKind::ExecutionCompleted {
                outcome: ExecutionOutcome::Failed,
                total_latency_ms: 10,
                ttft_ms: None,
                total_attempts: 1,
                final_route_id: None,
                final_provider_id: None,
                final_model: None,
                finish_reason: Some(LlmFinishReason::Other("stop sk-leak12".to_string())),
                usage: None,
                advisory_cost: Some(AdvisoryCostSummary {
                    currency: "USD".to_string(),
                    effective_date: "2026-12-31".to_string(),
                    source_label: Some("Bearer leak13".to_string()),
                    ..Default::default()
                }),
                failure_kind: Some(LlmFailureKind::Transient),
            },
        ),
    ];

    for event in events {
        let sanitized = sanitize_event(event);
        let json = serde_json::to_string(&sanitized).unwrap();
        for idx in 1..=13 {
            assert!(
                !json.contains(&format!("leak{idx}")),
                "leak{idx} appeared in {json}"
            );
        }
    }
}
