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

#[test]
fn llm_error_is_compact_to_avoid_large_err_clippy_warnings() {
    assert!(
        std::mem::size_of::<LlmError>() <= 40,
        "LlmError size regressed to {} bytes",
        std::mem::size_of::<LlmError>()
    );
}

#[test]
fn provider_error_accessors_source_chain_and_serde_roundtrip() {
    let err = LlmError::provider_with_source(
        LlmFailureKind::RateLimited {
            retry_after_ms: Some(1_500),
        },
        Some("openai".to_string()),
        Some("gpt-4o-mini".to_string()),
        Some(429),
        Some("rate_limit_exceeded".to_string()),
        Some(1_000),
        Box::new(std::io::Error::other("upstream timeout")),
    );

    assert_eq!(
        err.to_string(),
        "llm call failed: kind=RateLimited { retry_after_ms: Some(1500) }, provider=Some(\"openai\"), model=Some(\"gpt-4o-mini\"), status=Some(429)"
    );
    assert_eq!(
        err.failure_kind(),
        Some(&LlmFailureKind::RateLimited {
            retry_after_ms: Some(1_500)
        })
    );
    assert_eq!(err.status(), Some(429));
    // Unifies top-level retry_after_ms (1_000) and RateLimited nested hint (1_500) via max.
    assert_eq!(err.retry_after_ms(), Some(1_500));

    let provider_err = err.as_provider().expect("provider error");
    assert_eq!(provider_err.provider_id.as_deref(), Some("openai"));
    assert_eq!(provider_err.model.as_deref(), Some("gpt-4o-mini"));
    assert_eq!(
        provider_err.body_excerpt.as_deref(),
        Some("rate_limit_exceeded")
    );

    // 1-hop source() delegates directly to the underlying cause without a duplicate frame.
    let direct_source = std::error::Error::source(&err).expect("direct underlying io error");
    assert!(direct_source.to_string().contains("upstream timeout"));

    // Provider error without a cause returns None for source() (exact v0.4.8 behavior).
    let no_source = LlmError::provider(
        LlmFailureKind::RateLimited {
            retry_after_ms: Some(2_000),
        },
        None,
        None,
        Some(429),
        None,
        None,
    );
    assert!(std::error::Error::source(&no_source).is_none());
    assert_eq!(no_source.retry_after_ms(), Some(2_000));

    let json = serde_json::to_value(&err).unwrap();
    assert_eq!(json["Provider"]["status"], 429);
    assert_eq!(json["Provider"]["provider_id"], "openai");
    assert!(json["Provider"].get("source").is_none());

    let restored: LlmError = serde_json::from_value(json).unwrap();
    assert_eq!(restored.status(), Some(429));
    assert_eq!(restored.retry_after_ms(), Some(1_500));
    assert!(restored.as_provider().unwrap().source.is_none());

    // Deserializes raw v0.4.8 LlmError::Provider JSON shape without migration.
    let v048_json = serde_json::json!({
        "Provider": {
            "kind": "AuthRejected",
            "provider_id": "anthropic",
            "model": "claude-3-5-sonnet",
            "status": 401,
            "body_excerpt": "invalid_api_key",
            "retry_after_ms": null
        }
    });
    let from_v048: LlmError = serde_json::from_value(v048_json).unwrap();
    assert_eq!(
        from_v048.failure_kind(),
        Some(&LlmFailureKind::AuthRejected)
    );
    assert_eq!(from_v048.status(), Some(401));

    let unsupported = LlmError::unsupported("nope");
    assert!(unsupported.as_provider().is_none());
    assert!(unsupported.failure_kind().is_none());
    assert!(unsupported.status().is_none());
    assert!(unsupported.retry_after_ms().is_none());
}
