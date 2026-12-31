use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmRequest,
    LlmResponse,
};
use taiyi_llm_reliable::{
    CredentialPool, CredentialRef, LlmDriverFactory, LlmFallbackEventKind, LlmFallbackPolicy,
    LlmRoute, ProfileSuppressRegistry, RecordingFallbackEventSink, ReliableLlmDriverBuilder,
};

#[tokio::test]
async fn suppress_registry_skips_route_until_ttl_expires() {
    let registry = ProfileSuppressRegistry::default();

    registry
        .suppress("route-a", Duration::from_millis(25))
        .await;
    assert!(registry.is_suppressed("route-a").await);

    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(!registry.is_suppressed("route-a").await);
}

#[tokio::test]
async fn suppress_registry_can_clear_route() {
    let registry = ProfileSuppressRegistry::default();

    registry.suppress("route-a", Duration::from_secs(60)).await;
    registry.clear("route-a").await;

    assert!(!registry.is_suppressed("route-a").await);
}

#[derive(Clone)]
struct TextDriver(String);

#[async_trait]
impl LlmDriver for TextDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        Ok(text_response(&self.0))
    }
}

#[derive(Clone)]
struct StaticFactory;

#[async_trait]
impl LlmDriverFactory for StaticFactory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        Ok(Arc::new(TextDriver(route.route_id.clone())))
    }
}

#[derive(Clone)]
struct PlannedDriver {
    responses: Arc<Mutex<VecDeque<Result<LlmResponse, LlmError>>>>,
}

#[async_trait]
impl LlmDriver for PlannedDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        self.responses
            .lock()
            .expect("planned responses mutex poisoned")
            .pop_front()
            .expect("planned driver response exhausted")
    }
}

type PlannedResponses = Arc<Mutex<VecDeque<Result<LlmResponse, LlmError>>>>;

#[derive(Clone, Default)]
struct PlannedFactory {
    responses_by_route: Arc<Mutex<BTreeMap<String, PlannedResponses>>>,
}

impl PlannedFactory {
    fn with_route(self, route_id: &str, responses: Vec<Result<LlmResponse, LlmError>>) -> Self {
        self.responses_by_route
            .lock()
            .expect("planned factory mutex poisoned")
            .insert(
                route_id.to_string(),
                Arc::new(Mutex::new(VecDeque::from(responses))),
            );
        self
    }
}

#[async_trait]
impl LlmDriverFactory for PlannedFactory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        let responses = self
            .responses_by_route
            .lock()
            .expect("planned factory mutex poisoned")
            .get(&route.route_id)
            .cloned()
            .expect("missing planned route");
        Ok(Arc::new(PlannedDriver { responses }))
    }
}

fn text_response(text: &str) -> LlmResponse {
    LlmResponse {
        message: LlmAssistantMessage {
            content: vec![LlmContentBlock::Text(text.to_string())],
            tool_calls: Vec::new(),
        },
        usage: None,
        finish_reason: None,
        raw_provider_response: None,
    }
}

fn provider_error(kind: LlmFailureKind) -> LlmError {
    LlmError::provider(
        kind,
        Some("test-provider".to_string()),
        None,
        None,
        None,
        None,
    )
}

fn provider_error_with_metadata(
    kind: LlmFailureKind,
    status: Option<u16>,
    body_excerpt: Option<&str>,
    retry_after_ms: Option<u64>,
) -> LlmError {
    LlmError::provider(
        kind,
        Some("test-provider".to_string()),
        None,
        status,
        body_excerpt.map(str::to_string),
        retry_after_ms,
    )
}

fn test_policy() -> LlmFallbackPolicy {
    LlmFallbackPolicy {
        base_backoff_ms: 0,
        max_backoff_ms: 0,
        suppress_ttl_ms: 10_000,
        ..LlmFallbackPolicy::default()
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
async fn reliable_driver_uses_first_available_route() {
    let driver = ReliableLlmDriverBuilder::new(StaticFactory)
        .routes(vec![LlmRoute::new("primary", "static", "test")])
        .policy(LlmFallbackPolicy::default())
        .event_sink(Arc::new(RecordingFallbackEventSink::default()))
        .build()
        .unwrap();

    let response = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("primary".to_string())]
    );
}

#[test]
fn route_debug_redacts_inline_secret_values() {
    let route =
        LlmRoute::new("primary", "static", "test").with_credential_pool(CredentialPool::new(vec![
            CredentialRef::InlineSecret {
                value: "sk-route-secret".to_string(),
            },
        ]));

    let debug = format!("{route:?}");
    assert!(!debug.contains("sk-route-secret"));
    assert!(debug.contains("[REDACTED]"));
}

#[tokio::test]
async fn transient_failure_retries_same_route_then_succeeds() {
    let sink = Arc::new(RecordingFallbackEventSink::default());
    let driver = ReliableLlmDriverBuilder::new(PlannedFactory::default().with_route(
        "primary",
        vec![
            Err(provider_error(LlmFailureKind::Transient)),
            Ok(text_response("primary-ok")),
        ],
    ))
    .routes(vec![LlmRoute::new("primary", "static", "test")])
    .policy(test_policy())
    .event_sink(sink.clone())
    .build()
    .unwrap();

    let response = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("primary-ok".to_string())]
    );
    assert_eq!(sink.events().len(), 1);
}

#[tokio::test]
async fn provider_overloaded_retries_same_route() {
    let driver = ReliableLlmDriverBuilder::new(PlannedFactory::default().with_route(
        "primary",
        vec![
            Err(provider_error(LlmFailureKind::ProviderOverloaded)),
            Ok(text_response("primary-ok")),
        ],
    ))
    .routes(vec![LlmRoute::new("primary", "static", "test")])
    .policy(test_policy())
    .build()
    .unwrap();

    let response = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("primary-ok".to_string())]
    );
}

#[tokio::test]
async fn context_overflow_jumps_to_fallback_route() {
    let driver = ReliableLlmDriverBuilder::new(
        PlannedFactory::default()
            .with_route(
                "primary",
                vec![Err(provider_error(LlmFailureKind::ContextOverflow))],
            )
            .with_route("fallback", vec![Ok(text_response("fallback-ok"))]),
    )
    .routes(vec![
        LlmRoute::new("primary", "static", "test"),
        LlmRoute::new("fallback", "static", "test"),
    ])
    .policy(test_policy())
    .build()
    .unwrap();

    let response = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("fallback-ok".to_string())]
    );
}

#[tokio::test]
async fn schema_mismatch_jumps_to_fallback_route() {
    let driver = ReliableLlmDriverBuilder::new(
        PlannedFactory::default()
            .with_route(
                "primary",
                vec![Err(provider_error(LlmFailureKind::SchemaMismatch))],
            )
            .with_route("fallback", vec![Ok(text_response("fallback-ok"))]),
    )
    .routes(vec![
        LlmRoute::new("primary", "static", "test"),
        LlmRoute::new("fallback", "static", "test"),
    ])
    .policy(test_policy())
    .build()
    .unwrap();

    let response = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("fallback-ok".to_string())]
    );
}

#[tokio::test]
async fn invalid_request_does_not_retry_or_fallback_by_default() {
    let driver = ReliableLlmDriverBuilder::new(
        PlannedFactory::default()
            .with_route(
                "primary",
                vec![Err(provider_error(LlmFailureKind::InvalidRequest))],
            )
            .with_route("fallback", vec![Ok(text_response("fallback-ok"))]),
    )
    .routes(vec![
        LlmRoute::new("primary", "static", "test"),
        LlmRoute::new("fallback", "static", "test"),
    ])
    .policy(test_policy())
    .build()
    .unwrap();

    let error = driver.complete(empty_request()).await.unwrap_err();
    assert!(matches!(
        error,
        LlmError::Provider(provider) if provider.kind == LlmFailureKind::InvalidRequest
    ));
}

#[tokio::test]
async fn exhausted_route_is_suppressed_and_skipped_on_next_call() {
    let suppress = Arc::new(ProfileSuppressRegistry::default());
    let factory = PlannedFactory::default()
        .with_route(
            "primary",
            vec![
                Err(provider_error(LlmFailureKind::Transient)),
                Err(provider_error(LlmFailureKind::Transient)),
                Ok(text_response("primary-would-succeed-if-not-suppressed")),
            ],
        )
        .with_route(
            "fallback",
            vec![
                Ok(text_response("fallback-first")),
                Ok(text_response("fallback-second")),
            ],
        );
    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![
            LlmRoute::new("primary", "static", "test"),
            LlmRoute::new("fallback", "static", "test"),
        ])
        .policy(test_policy())
        .suppress_registry(suppress)
        .build()
        .unwrap();

    let first = driver.complete(empty_request()).await.unwrap();
    let second = driver.complete(empty_request()).await.unwrap();

    assert_eq!(
        first.message.content,
        vec![LlmContentBlock::Text("fallback-first".to_string())]
    );
    assert_eq!(
        second.message.content,
        vec![LlmContentBlock::Text("fallback-second".to_string())]
    );
}

#[tokio::test]
async fn event_sink_records_route_failed_and_fallback_selected() {
    let sink = Arc::new(RecordingFallbackEventSink::default());
    let mut request = empty_request();
    request.metadata.request_id = Some("req-events".to_string());
    let driver = ReliableLlmDriverBuilder::new(
        PlannedFactory::default()
            .with_route(
                "primary",
                vec![Err(provider_error(LlmFailureKind::ContextOverflow))],
            )
            .with_route("fallback", vec![Ok(text_response("fallback-ok"))]),
    )
    .routes(vec![
        LlmRoute::new("primary", "static", "test"),
        LlmRoute::new("fallback", "static", "test"),
    ])
    .policy(test_policy())
    .event_sink(sink.clone())
    .build()
    .unwrap();

    let response = driver.complete(request).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("fallback-ok".to_string())]
    );

    let events = sink.events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, LlmFallbackEventKind::RouteFailed);
    assert_eq!(events[1].kind, LlmFallbackEventKind::FallbackSelected);
    assert_eq!(events[0].request_id.as_deref(), Some("req-events"));
}

#[tokio::test]
async fn route_failed_event_records_retry_after_and_bounded_diagnostic_code() {
    let sink = Arc::new(RecordingFallbackEventSink::default());
    let mut request = empty_request();
    request.metadata.request_id = Some("req-retry-after".to_string());
    let driver = ReliableLlmDriverBuilder::new(
        PlannedFactory::default()
            .with_route(
                "primary",
                vec![Err(provider_error_with_metadata(
                    LlmFailureKind::RateLimited {
                        retry_after_ms: Some(2_000),
                    },
                    Some(429),
                    Some("rate_limit_exceeded: sk-live-secret"),
                    Some(2_000),
                ))],
            )
            .with_route("fallback", vec![Ok(text_response("fallback-ok"))]),
    )
    .routes(vec![
        LlmRoute::new("primary", "openai-primary", "gpt-4o-mini"),
        LlmRoute::new("fallback", "static", "test"),
    ])
    .policy(LlmFallbackPolicy {
        max_attempts_per_route: 1,
        ..test_policy()
    })
    .event_sink(sink.clone())
    .build()
    .unwrap();

    driver.complete(request).await.unwrap();

    let events = sink.events();
    let route_failed = events
        .iter()
        .find(|event| event.kind == LlmFallbackEventKind::RouteFailed)
        .unwrap();
    assert_eq!(route_failed.retry_after_ms, Some(2_000));
    assert_eq!(route_failed.status, Some(429));
    assert_eq!(
        route_failed.diagnostic_code.as_deref(),
        Some("rate_limit_exceeded")
    );
    assert!(!serde_json::to_string(route_failed)
        .unwrap()
        .contains("sk-live-secret"));
}

#[tokio::test]
async fn rate_limit_rotates_credential_before_retry() {
    let sink = Arc::new(RecordingFallbackEventSink::default());
    let route =
        LlmRoute::new("primary", "static", "test").with_credential_pool(CredentialPool::new(vec![
            CredentialRef::InlineSecret {
                value: "sk-primary-a".to_string(),
            },
            CredentialRef::InlineSecret {
                value: "sk-primary-b".to_string(),
            },
        ]));
    let driver = ReliableLlmDriverBuilder::new(PlannedFactory::default().with_route(
        "primary",
        vec![
            Err(provider_error(LlmFailureKind::RateLimited {
                retry_after_ms: None,
            })),
            Ok(text_response("primary-ok")),
        ],
    ))
    .routes(vec![route])
    .policy(test_policy())
    .event_sink(sink.clone())
    .build()
    .unwrap();

    let response = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("primary-ok".to_string())]
    );

    let events = sink.events();
    assert_eq!(events.len(), 1);
    assert!(events[0].credential_rotated);
    assert!(!format!("{events:?}").contains("sk-primary"));
}

#[tokio::test]
async fn auth_rejected_with_single_credential_falls_back_without_rotation() {
    let sink = Arc::new(RecordingFallbackEventSink::default());
    let route =
        LlmRoute::new("primary", "static", "test").with_credential_pool(CredentialPool::new(vec![
            CredentialRef::InlineSecret {
                value: "sk-primary-only".to_string(),
            },
        ]));
    let driver = ReliableLlmDriverBuilder::new(
        PlannedFactory::default()
            .with_route(
                "primary",
                vec![Err(provider_error(LlmFailureKind::AuthRejected))],
            )
            .with_route("fallback", vec![Ok(text_response("fallback-ok"))]),
    )
    .routes(vec![route, LlmRoute::new("fallback", "static", "test")])
    .policy(test_policy())
    .event_sink(sink.clone())
    .build()
    .unwrap();

    let response = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("fallback-ok".to_string())]
    );

    let events = sink.events();
    assert!(events.iter().all(|event| !event.credential_rotated));
    assert!(!format!("{events:?}").contains("sk-primary-only"));
}

#[tokio::test]
async fn reliable_driver_error_does_not_expose_secret_material() {
    let route =
        LlmRoute::new("primary", "static", "test").with_credential_pool(CredentialPool::new(vec![
            CredentialRef::InlineSecret {
                value: "sk-error-secret".to_string(),
            },
        ]));
    let driver = ReliableLlmDriverBuilder::new(PlannedFactory::default().with_route(
        "primary",
        vec![Err(provider_error(LlmFailureKind::InvalidRequest))],
    ))
    .routes(vec![route])
    .policy(test_policy())
    .build()
    .unwrap();

    let error = driver.complete(empty_request()).await.unwrap_err();
    let display = format!("{error}");
    let debug = format!("{error:?}");

    assert!(!display.contains("sk-error-secret"));
    assert!(!debug.contains("sk-error-secret"));
}
