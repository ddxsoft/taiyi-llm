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
        classify_provider_error(400, None, "invalid request body"),
        LlmFailureKind::InvalidRequest
    );
}

#[test]
fn maps_schema_and_tool_payload_errors_to_schema_mismatch() {
    assert_eq!(
        classify_provider_error(
            400,
            None,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"tools.0.input_schema: invalid JSON schema"}}"#,
        ),
        LlmFailureKind::SchemaMismatch
    );
    assert_eq!(
        classify_provider_error(
            422,
            None,
            r#"{"error":{"message":"tool_use input does not match schema"}}"#,
        ),
        LlmFailureKind::SchemaMismatch
    );
}

#[test]
fn maps_quota_exceeded_errors_to_quota_exceeded() {
    assert_eq!(
        classify_provider_error(429, None, r#"{"error":{"message":"quota exceeded"}}"#),
        LlmFailureKind::QuotaExceeded
    );
    assert_eq!(
        classify_provider_error(402, None, r#"{"error":{"message":"insufficient quota"}}"#),
        LlmFailureKind::QuotaExceeded
    );
}

#[test]
fn retry_after_supports_seconds_and_omits_invalid_values() {
    assert_eq!(parse_retry_after_ms(Some("3")), Some(3_000));
    assert_eq!(parse_retry_after_ms(Some("not-a-number")), None);
    assert_eq!(parse_retry_after_ms(None), None);
}

#[test]
fn parses_retry_after_seconds_and_http_date() {
    assert_eq!(parse_retry_after_ms(Some("2")), Some(2_000));
    assert!(parse_retry_after_ms(Some("Mon, 21 Oct 2030 07:28:00 GMT")).is_some());
}

#[test]
fn ignores_invalid_retry_after_values() {
    assert_eq!(parse_retry_after_ms(Some("not-a-date")), None);
    assert_eq!(parse_retry_after_ms(Some("-1")), None);
    assert_eq!(parse_retry_after_ms(None), None);
}

#[test]
fn rate_limit_classification_carries_retry_after_hint() {
    assert_eq!(
        classify_provider_error(429, Some("2"), r#"{"error":{"message":"rate limited"}}"#),
        LlmFailureKind::RateLimited {
            retry_after_ms: Some(2_000)
        }
    );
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

#[test]
fn bounded_body_excerpt_redacts_streaming_secrets_and_limits_size() {
    let body = r#"{"error":{"message":"stream failed","api_key":"sk-stream-secret","raw_chunk":"abcdefghijklmnopqrstuvwxyz"}}"#;
    let excerpt = bounded_body_excerpt(body, 48);

    assert!(excerpt.len() <= 48);
    assert!(!excerpt.contains("sk-stream-secret"));
    assert!(!excerpt.contains("api_key"));
}

#[test]
fn streaming_timeout_and_provider_error_statuses_remain_retryable() {
    assert_eq!(
        classify_provider_error(408, None, "stream timeout before first event"),
        LlmFailureKind::Transient
    );
    assert_eq!(
        classify_provider_error(503, None, "stream overloaded"),
        LlmFailureKind::ProviderOverloaded
    );
}

#[test]
fn preserves_auth_rate_limit_and_server_status_when_body_mentions_schema() {
    assert_eq!(
        classify_provider_error(
            401,
            None,
            r#"{"error":"invalid token for schema endpoint"}"#
        ),
        LlmFailureKind::AuthRejected
    );
    assert_eq!(
        classify_provider_error(
            429,
            Some("3"),
            r#"{"error":"rate limit on schema request"}"#
        ),
        LlmFailureKind::RateLimited {
            retry_after_ms: Some(3_000),
        }
    );
    assert_eq!(
        classify_provider_error(500, None, r#"{"error":"internal schema validator crash"}"#),
        LlmFailureKind::Transient
    );
}

#[test]
fn redacts_quoted_bearer_tokens_and_additional_key_prefixes() {
    let body = r#"{"msg":"rejected Bearer tok-secret-123 and gsk_groq123 xai-key456 AIzaGoogle789 hf_token000"}"#;
    let excerpt = bounded_body_excerpt(body, 256);

    assert!(!excerpt.contains("tok-secret-123"), "{excerpt}");
    assert!(!excerpt.contains("gsk_groq123"), "{excerpt}");
    assert!(!excerpt.contains("xai-key456"), "{excerpt}");
    assert!(!excerpt.contains("AIzaGoogle789"), "{excerpt}");
    assert!(!excerpt.contains("hf_token000"), "{excerpt}");
    assert!(excerpt.contains("Bearer [REDACTED]"), "{excerpt}");
}

#[test]
fn maps_gemini_and_openai_responses_error_shapes() {
    // Gemini RESOURCE_EXHAUSTED: rate limit vs quota
    assert_eq!(
        classify_provider_error(
            429,
            Some("5"),
            r#"{"error":{"code":429,"message":"Resource has been exhausted (e.g. check rate limit).","status":"RESOURCE_EXHAUSTED"}}"#
        ),
        LlmFailureKind::RateLimited {
            retry_after_ms: Some(5_000)
        }
    );
    assert_eq!(
        classify_provider_error(
            429,
            None,
            r#"{"error":{"code":429,"message":"Quota exceeded for quota metric 'Generate Content API requests per day'","status":"RESOURCE_EXHAUSTED"}}"#
        ),
        LlmFailureKind::QuotaExceeded
    );
    // Gemini context overflow and schema mismatch
    assert_eq!(
        classify_provider_error(
            400,
            None,
            r#"{"error":{"code":400,"message":"The input token count (1500000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}"#
        ),
        LlmFailureKind::ContextOverflow
    );
    assert_eq!(
        classify_provider_error(
            400,
            None,
            r#"{"error":{"code":400,"message":"Invalid value at 'generation_config.response_json_schema'","status":"INVALID_ARGUMENT"}}"#
        ),
        LlmFailureKind::SchemaMismatch
    );
    // OpenAI Responses API error codes
    assert_eq!(
        classify_provider_error(
            400,
            None,
            r#"{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"Your input exceeds the context window"}}"#
        ),
        LlmFailureKind::ContextOverflow
    );
    assert_eq!(
        classify_provider_error(
            429,
            None,
            r#"{"error":{"type":"insufficient_quota","code":"insufficient_quota","message":"Check your plan"}}"#
        ),
        LlmFailureKind::QuotaExceeded
    );
    assert_eq!(
        classify_provider_error(
            400,
            None,
            r#"{"error":{"type":"invalid_request_error","code":"invalid_json_schema","message":"additionalProperties must be false"}}"#
        ),
        LlmFailureKind::SchemaMismatch
    );
    // Additional Gemini status & schema cases
    assert_eq!(
        classify_provider_error(
            403,
            None,
            r#"{"error":{"code":403,"message":"API key not valid.","status":"PERMISSION_DENIED"}}"#
        ),
        LlmFailureKind::AuthRejected
    );
    assert_eq!(
        classify_provider_error(
            503,
            None,
            r#"{"error":{"code":503,"message":"The model is overloaded.","status":"UNAVAILABLE"}}"#
        ),
        LlmFailureKind::ProviderOverloaded
    );
    assert_eq!(
        classify_provider_error(
            504,
            None,
            r#"{"error":{"code":504,"message":"Deadline expired.","status":"DEADLINE_EXCEEDED"}}"#
        ),
        LlmFailureKind::Transient
    );
    assert_eq!(
        classify_provider_error(
            400,
            None,
            r#"{"error":{"code":400,"message":"Invalid tools.function_declarations[0]","status":"INVALID_ARGUMENT"}}"#
        ),
        LlmFailureKind::SchemaMismatch
    );
    assert_eq!(
        classify_provider_error(
            400,
            None,
            r#"{"error":{"code":400,"message":"MALFORMED_FUNCTION_CALL","status":"INVALID_ARGUMENT"}}"#
        ),
        LlmFailureKind::SchemaMismatch
    );
}

#[test]
fn redacts_truncated_json_passwords_and_secrets_consistently() {
    let truncated = r#"{"password":"hunter2","passwd":"secret99","x-goog-api-key":"AIzaTruncated123","detail":"cut"#;
    let once = bounded_body_excerpt(truncated, 512);
    let twice = bounded_body_excerpt(&once, 512);
    assert_eq!(once, twice);
    assert!(!once.contains("hunter2"), "{once}");
    assert!(!once.contains("secret99"), "{once}");
    assert!(!once.contains("AIzaTruncated123"), "{once}");
}

#[test]
fn redacts_gemini_headers_query_params_extra_prefixes_utf8_and_is_idempotent() {
    let raw = concat!(
        "错误详情: POST https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key=AIzaSySecret123&token=tok999 ",
        "x-goog-api-key: AIzaSyHeaderSecret ",
        "Authorization: Basic dXNlcjpwYXNz ",
        "ghp_GitHubSecret123 gho_OAuthSecret456 AKIAIOSFODNN7EXAMPLE ",
        "\"refresh_token\":\"rt-secret-777\" \\\"client_secret\\\":\\\"cs-secret-888\\\""
    );
    let once = bounded_body_excerpt(raw, 512);
    let twice = bounded_body_excerpt(&once, 512);

    assert_eq!(once, twice, "redaction must be idempotent");
    for secret in [
        "AIzaSySecret123",
        "tok999",
        "AIzaSyHeaderSecret",
        "dXNlcjpwYXNz",
        "ghp_GitHubSecret123",
        "gho_OAuthSecret456",
        "AKIAIOSFODNN7EXAMPLE",
        "rt-secret-777",
        "cs-secret-888",
    ] {
        assert!(!once.contains(secret), "leaked secret {secret} in: {once}");
    }
    assert!(once.starts_with("错误详情:"), "{once}");

    // JSON shape with x-goog-api-key and nested query string
    let json_raw = r#"{"x-goog-api-key":"AIzaJsonKey","error":{"message":"failed at https://api.example?key=AIzaNested&foo=bar"}}"#;
    let json_once = bounded_body_excerpt(json_raw, 512);
    let json_twice = bounded_body_excerpt(&json_once, 512);
    assert_eq!(json_once, json_twice);
    assert!(!json_once.contains("AIzaJsonKey"), "{json_once}");
    assert!(!json_once.contains("AIzaNested"), "{json_once}");
    assert!(!json_once.contains("x-goog-api-key"), "{json_once}");
}
