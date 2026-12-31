use std::sync::Arc;

use async_trait::async_trait;
use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmRequest,
    LlmResponse,
};
use taiyi_llm_reliable::{
    LlmDriverFactory, LlmFallbackEvent, LlmFallbackEventSink, LlmFallbackPolicy, LlmRoute,
    RecordingFallbackEventSink, ReliableLlmDriverBuilder,
};

#[test]
fn fallback_policy_defaults_match_v0_1_rules() {
    let policy = LlmFallbackPolicy::default();

    assert_eq!(policy.max_attempts_per_route, 2);
    assert!(policy.should_retry_within_route(&LlmFailureKind::Transient));
    assert!(policy.should_retry_within_route(&LlmFailureKind::ProviderOverloaded));
    assert!(!policy.should_retry_within_route(&LlmFailureKind::InvalidRequest));
    assert!(policy.should_fallback(&LlmFailureKind::ContextOverflow));
}

#[test]
fn fallback_policy_handles_schema_mismatch_and_quota_exceeded() {
    let policy = LlmFallbackPolicy::default();

    assert!(!policy.should_retry_within_route(&LlmFailureKind::SchemaMismatch));
    assert!(policy.should_fallback(&LlmFailureKind::SchemaMismatch));
    assert!(!policy.should_retry_within_route(&LlmFailureKind::QuotaExceeded));
    assert!(policy.should_fallback(&LlmFailureKind::QuotaExceeded));
}

#[tokio::test]
async fn recording_event_sink_stores_sanitized_events() {
    let sink = RecordingFallbackEventSink::default();
    let event = LlmFallbackEvent::route_failed(
        "req-1",
        LlmRoute::new("primary", "openai", "gpt-test"),
        LlmFailureKind::AuthRejected,
    );

    sink.record(event).await.unwrap();

    let events = sink.events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].request_id.as_deref(), Some("req-1"));
    assert!(!format!("{events:?}").contains("sk-"));
    assert!(!format!("{events:?}").contains("Bearer "));
}

#[tokio::test]
async fn fallback_events_do_not_serialize_secrets_prompts_or_raw_bodies() {
    let serialized = serde_json::to_string(&LlmFallbackEvent {
        kind: taiyi_llm_reliable::LlmFallbackEventKind::RouteFailed,
        request_id: Some("req-redaction".to_string()),
        route_id: "primary".to_string(),
        provider_id: "openai-primary".to_string(),
        model: "gpt-4o-mini".to_string(),
        failure_kind: Some(LlmFailureKind::RateLimited {
            retry_after_ms: Some(2_000),
        }),
        attempt: Some(1),
        credential_rotated: true,
        status: Some(429),
        retry_after_ms: Some(2_000),
        diagnostic_code: Some("rate_limit_exceeded".to_string()),
        stream_phase: Some("before_first_visible_event".to_string()),
    })
    .unwrap();

    assert!(serialized.contains("stream_phase"));
    assert!(!serialized.contains("sk-"));
    assert!(!serialized.contains("Bearer "));
    assert!(!serialized.contains("x-api-key"));
    assert!(!serialized.contains("full prompt"));
    assert!(!serialized.contains("full raw response"));
    assert!(!serialized.contains("prompt"));
    assert!(!serialized.contains("raw"));
}

#[derive(Debug, Default)]
struct FailingSink;

#[async_trait]
impl LlmFallbackEventSink for FailingSink {
    async fn record(&self, _event: LlmFallbackEvent) -> Result<(), LlmError> {
        Err(LlmError::unsupported("sink failed"))
    }
}

#[derive(Clone)]
struct StaticFactory;

#[async_trait]
impl LlmDriverFactory for StaticFactory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        match route.route_id.as_str() {
            "primary" => Ok(Arc::new(ErrorDriver)),
            "fallback" => Ok(Arc::new(TextDriver("fallback-ok"))),
            _ => Err(LlmError::unsupported("unknown route")),
        }
    }
}

struct ErrorDriver;

#[async_trait]
impl LlmDriver for ErrorDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        Err(LlmError::provider(
            LlmFailureKind::ContextOverflow,
            Some("primary".to_string()),
            None,
            None,
            None,
            None,
        ))
    }
}

struct TextDriver(&'static str);

#[async_trait]
impl LlmDriver for TextDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        Ok(LlmResponse {
            message: LlmAssistantMessage {
                content: vec![LlmContentBlock::Text(self.0.to_string())],
                tool_calls: Vec::new(),
            },
            usage: None,
            finish_reason: None,
            raw_provider_response: None,
        })
    }
}

fn empty_request() -> LlmRequest {
    LlmRequest {
        messages: Vec::new(),
        system: None,
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: Default::default(),
        ..Default::default()
    }
}

#[tokio::test]
async fn failing_event_sink_does_not_prevent_fallback_success() {
    let driver = ReliableLlmDriverBuilder::new(StaticFactory)
        .routes(vec![
            LlmRoute::new("primary", "static", "test"),
            LlmRoute::new("fallback", "static", "test"),
        ])
        .event_sink(Arc::new(FailingSink))
        .build()
        .unwrap();

    let response = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("fallback-ok".to_string())]
    );
}

#[test]
fn diagnostic_code_extracts_structured_json_error_codes_instead_of_generic_error() {
    let route = LlmRoute::new("primary", "openai", "gpt-4o");

    let openai_event = LlmFallbackEvent::new(
        taiyi_llm_reliable::LlmFallbackEventKind::RouteFailed,
        Some("req-1".into()),
        &route,
        Some(LlmFailureKind::RateLimited {
            retry_after_ms: Some(1_000),
        }),
        Some(1),
        false,
    )
    .with_provider_metadata(
        Some(429),
        Some(1_000),
        Some(r#"{"error":{"message":"slow down","type":"requests","code":"rate_limit_exceeded"}}"#),
    );
    assert_eq!(
        openai_event.diagnostic_code.as_deref(),
        Some("rate_limit_exceeded")
    );

    let anthropic_event = LlmFallbackEvent::new(
        taiyi_llm_reliable::LlmFallbackEventKind::RouteFailed,
        Some("req-2".into()),
        &route,
        Some(LlmFailureKind::ProviderOverloaded),
        Some(1),
        false,
    )
    .with_provider_metadata(
        Some(529),
        None,
        Some(r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#),
    );
    assert_eq!(
        anthropic_event.diagnostic_code.as_deref(),
        Some("overloaded_error")
    );
}
