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
