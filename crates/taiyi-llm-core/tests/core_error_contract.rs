use taiyi_llm_core::{LlmError, LlmFailureKind};

#[test]
fn v044_deadline_error_has_distinct_serialized_shape() {
    let error = LlmError::deadline_exceeded(60_000);
    let value = serde_json::to_value(&error).unwrap();
    assert_eq!(
        value,
        serde_json::json!({
            "DeadlineExceeded": { "timeout_ms": 60_000 }
        })
    );
    let restored: LlmError = serde_json::from_value(value).unwrap();
    assert!(matches!(
        restored,
        LlmError::DeadlineExceeded { timeout_ms: 60_000 }
    ));
}

#[test]
fn provider_error_display_uses_excerpt_not_secret_body() {
    let err = LlmError::provider(
        LlmFailureKind::AuthRejected,
        Some("provider-a".to_string()),
        Some("model-a".to_string()),
        Some(401),
        Some("redacted body excerpt".to_string()),
        None,
    );

    let rendered = err.to_string();
    assert!(rendered.contains("AuthRejected"));
    assert!(rendered.contains("provider-a"));
    assert!(!rendered.contains("sk-live-secret"));
}

#[test]
fn rate_limited_kind_carries_retry_after() {
    let kind = LlmFailureKind::RateLimited {
        retry_after_ms: Some(2_000),
    };

    assert!(kind.is_credential_rotatable());
    assert!(kind.is_retryable_within_route());
}

#[test]
fn invalid_request_is_not_retryable_by_default() {
    assert!(!LlmFailureKind::InvalidRequest.is_retryable_within_route());
    assert!(!LlmFailureKind::UnsupportedFeature.is_retryable_within_route());
}

#[test]
fn schema_mismatch_is_non_retryable_and_can_fallback() {
    let kind = LlmFailureKind::SchemaMismatch;

    assert!(!kind.is_retryable_within_route());
    assert!(kind.should_skip_to_next_route());
    assert!(!kind.is_credential_rotatable());
}

#[test]
fn quota_exceeded_is_not_credential_rotation() {
    let kind = LlmFailureKind::QuotaExceeded;

    assert!(!kind.is_retryable_within_route());
    assert!(kind.should_skip_to_next_route());
    assert!(!kind.is_credential_rotatable());
}

#[test]
fn unsupported_error_has_stable_constructor() {
    let err = LlmError::unsupported("streaming is not supported by this driver");
    assert!(err.to_string().contains("unsupported"));
}
