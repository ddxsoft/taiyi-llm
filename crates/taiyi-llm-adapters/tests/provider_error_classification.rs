use taiyi_llm_adapters::error_classification::{
    bounded_body_excerpt, classify_provider_error, parse_retry_after_ms,
};
use taiyi_llm_core::LlmFailureKind;

#[test]
fn maps_auth_rate_limit_context_timeout_overload_and_invalid_request() {
    assert_eq!(
        classify_provider_error(401, None, "bad key"),
        LlmFailureKind::AuthRejected
    );
    assert_eq!(
        classify_provider_error(429, Some("2"), "rate limit"),
        LlmFailureKind::RateLimited {
            retry_after_ms: Some(2_000),
        }
    );
    assert_eq!(
        classify_provider_error(400, None, "context length exceeded"),
        LlmFailureKind::ContextOverflow
    );
    assert_eq!(
        classify_provider_error(408, None, "timeout"),
        LlmFailureKind::Transient
    );
    assert_eq!(
        classify_provider_error(503, None, "overloaded"),
        LlmFailureKind::ProviderOverloaded
    );
    assert_eq!(
        classify_provider_error(400, None, "invalid schema"),
        LlmFailureKind::InvalidRequest
    );
}

#[test]
fn maps_anthropic_tool_schema_errors_to_invalid_request() {
    assert_eq!(
        classify_provider_error(
            400,
            None,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"tools.0.input_schema: invalid JSON schema"}}"#,
        ),
        LlmFailureKind::InvalidRequest
    );
    assert_eq!(
        classify_provider_error(
            422,
            None,
            r#"{"error":{"message":"tool_use input does not match schema"}}"#,
        ),
        LlmFailureKind::InvalidRequest
    );
}

#[test]
fn retry_after_supports_seconds_and_omits_invalid_values() {
    assert_eq!(parse_retry_after_ms(Some("3")), Some(3_000));
    assert_eq!(parse_retry_after_ms(Some("not-a-number")), None);
    assert_eq!(parse_retry_after_ms(None), None);
}

#[test]
fn body_excerpt_is_bounded_and_redacts_common_secret_shapes() {
    let body = r#"{"error":"bad","api_key":"sk-live-secret","authorization":"Bearer token-value"}"#;
    let excerpt = bounded_body_excerpt(body, 32);

    assert!(excerpt.len() <= 32);
    assert!(!excerpt.contains("sk-live-secret"));
    assert!(!excerpt.contains("Bearer token-value"));
}

#[test]
fn anthropic_error_excerpt_is_bounded_and_redacts_x_api_key_shape() {
    let body = format!(
        "{}{}",
        r#"{"error":{"message":"bad anthropic key"},"x-api-key":"sk-ant-secret-value","details":""#,
        "x".repeat(5000)
    );
    let excerpt = bounded_body_excerpt(&body, 4096);

    assert!(excerpt.len() <= 4096);
    assert!(!excerpt.contains("sk-ant-secret-value"));
    assert!(!excerpt.contains("x-api-key\":\"sk-ant-secret-value"));
}
