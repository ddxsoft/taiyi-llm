use std::{
    collections::{BTreeMap, VecDeque},
    pin::Pin,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use futures_util::{stream, Stream, StreamExt};
use taiyi_llm_core::{
    LlmDriver, LlmError, LlmFailureKind, LlmRequest, LlmResponse, LlmStreamEvent,
};
use taiyi_llm_reliable::{
    LlmDriverFactory, LlmFallbackPolicy, LlmRoute, RecordingFallbackEventSink,
    ReliableLlmDriverBuilder,
};

type StreamItem = Result<LlmStreamEvent, LlmError>;
type PlannedStreams = Arc<Mutex<VecDeque<Vec<StreamItem>>>>;

#[derive(Clone)]
struct PlannedStreamDriver {
    streams: PlannedStreams,
}

#[async_trait]
impl LlmDriver for PlannedStreamDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        Err(LlmError::unsupported("complete unused in streaming tests"))
    }

    fn stream(
        &self,
        _req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let events = self
            .streams
            .lock()
            .expect("planned streams mutex poisoned")
            .pop_front()
            .expect("planned stream exhausted");
        Box::pin(stream::iter(events))
    }
}

#[derive(Clone, Default)]
struct PlannedStreamFactory {
    streams_by_route: Arc<Mutex<BTreeMap<String, PlannedStreams>>>,
}

impl PlannedStreamFactory {
    fn with_route(self, route_id: &str, streams: Vec<Vec<StreamItem>>) -> Self {
        self.streams_by_route
            .lock()
            .expect("planned factory mutex poisoned")
            .insert(
                route_id.to_string(),
                Arc::new(Mutex::new(VecDeque::from(streams))),
            );
        self
    }
}

#[async_trait]
impl LlmDriverFactory for PlannedStreamFactory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        let streams = self
            .streams_by_route
            .lock()
            .expect("planned factory mutex poisoned")
            .get(&route.route_id)
            .cloned()
            .expect("missing planned route");
        Ok(Arc::new(PlannedStreamDriver { streams }))
    }
}

fn provider_error(kind: LlmFailureKind) -> LlmError {
    LlmError::provider(
        kind,
        Some("test-provider".to_string()),
        Some("test-model".to_string()),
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
        Some("test-model".to_string()),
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

async fn collect_stream(
    driver: &impl LlmDriver,
    req: LlmRequest,
) -> Vec<Result<LlmStreamEvent, LlmError>> {
    driver.stream(req).collect::<Vec<_>>().await
}

fn assert_ok_events(events: Vec<Result<LlmStreamEvent, LlmError>>, expected: Vec<LlmStreamEvent>) {
    let actual = events
        .into_iter()
        .map(Result::unwrap)
        .collect::<Vec<LlmStreamEvent>>();
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn stream_retries_same_route_before_first_visible_event() {
    let driver = ReliableLlmDriverBuilder::new(PlannedStreamFactory::default().with_route(
        "primary",
        vec![
            vec![Err(provider_error(LlmFailureKind::Transient))],
            vec![
                Ok(LlmStreamEvent::MessageStart),
                Ok(LlmStreamEvent::TextDelta("ok".to_string())),
                Ok(LlmStreamEvent::MessageEnd {
                    finish_reason: None,
                }),
            ],
        ],
    ))
    .routes(vec![LlmRoute::new("primary", "static", "test")])
    .policy(test_policy())
    .build()
    .unwrap();

    let events = collect_stream(&driver, empty_request()).await;

    assert_ok_events(
        events,
        vec![
            LlmStreamEvent::MessageStart,
            LlmStreamEvent::TextDelta("ok".to_string()),
            LlmStreamEvent::MessageEnd {
                finish_reason: None,
            },
        ],
    );
}

#[tokio::test]
async fn stream_falls_back_before_first_visible_event() {
    let driver = ReliableLlmDriverBuilder::new(
        PlannedStreamFactory::default()
            .with_route(
                "primary",
                vec![vec![Err(provider_error(LlmFailureKind::ContextOverflow))]],
            )
            .with_route(
                "fallback",
                vec![vec![
                    Ok(LlmStreamEvent::MessageStart),
                    Ok(LlmStreamEvent::TextDelta("fallback".to_string())),
                    Ok(LlmStreamEvent::MessageEnd {
                        finish_reason: None,
                    }),
                ]],
            ),
    )
    .routes(vec![
        LlmRoute::new("primary", "static", "test"),
        LlmRoute::new("fallback", "static", "test"),
    ])
    .policy(test_policy())
    .build()
    .unwrap();

    let events = collect_stream(&driver, empty_request()).await;

    assert_ok_events(
        events,
        vec![
            LlmStreamEvent::MessageStart,
            LlmStreamEvent::TextDelta("fallback".to_string()),
            LlmStreamEvent::MessageEnd {
                finish_reason: None,
            },
        ],
    );
}

#[tokio::test]
async fn stream_does_not_fallback_after_text_delta() {
    let driver = ReliableLlmDriverBuilder::new(
        PlannedStreamFactory::default()
            .with_route(
                "primary",
                vec![vec![
                    Ok(LlmStreamEvent::MessageStart),
                    Ok(LlmStreamEvent::TextDelta("partial".to_string())),
                    Err(provider_error(LlmFailureKind::Transient)),
                ]],
            )
            .with_route(
                "fallback",
                vec![vec![Ok(LlmStreamEvent::TextDelta(
                    "must-not-emit".to_string(),
                ))]],
            ),
    )
    .routes(vec![
        LlmRoute::new("primary", "static", "test"),
        LlmRoute::new("fallback", "static", "test"),
    ])
    .policy(test_policy())
    .build()
    .unwrap();

    let events = collect_stream(&driver, empty_request()).await;

    assert_eq!(events.len(), 3);
    assert_eq!(events[0].as_ref().unwrap(), &LlmStreamEvent::MessageStart);
    assert_eq!(
        events[1].as_ref().unwrap(),
        &LlmStreamEvent::TextDelta("partial".to_string())
    );
    assert!(matches!(
        &events[2],
        Err(LlmError::Provider(provider)) if provider.kind == LlmFailureKind::Transient
    ));
}

#[tokio::test]
async fn stream_does_not_fallback_during_tool_arguments_delta() {
    let driver = ReliableLlmDriverBuilder::new(
        PlannedStreamFactory::default()
            .with_route(
                "primary",
                vec![vec![
                    Ok(LlmStreamEvent::MessageStart),
                    Ok(LlmStreamEvent::ToolCallStart {
                        id: "tool-1".to_string(),
                        name: "search".to_string(),
                    }),
                    Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                        id: "tool-1".to_string(),
                        delta: "{\"q\"".to_string(),
                    }),
                    Err(provider_error(LlmFailureKind::SchemaMismatch)),
                ]],
            )
            .with_route(
                "fallback",
                vec![vec![Ok(LlmStreamEvent::TextDelta(
                    "must-not-emit".to_string(),
                ))]],
            ),
    )
    .routes(vec![
        LlmRoute::new("primary", "static", "test"),
        LlmRoute::new("fallback", "static", "test"),
    ])
    .policy(test_policy())
    .build()
    .unwrap();

    let events = collect_stream(&driver, empty_request()).await;

    assert_eq!(events.len(), 4);
    assert!(matches!(
        &events[3],
        Err(LlmError::Provider(provider)) if provider.kind == LlmFailureKind::SchemaMismatch
    ));
}

#[tokio::test]
async fn stream_route_failed_event_records_phase_before_first_visible_event() {
    let sink = Arc::new(RecordingFallbackEventSink::default());
    let mut request = empty_request();
    request.metadata.request_id = Some("req-stream-phase".to_string());

    let driver = ReliableLlmDriverBuilder::new(
        PlannedStreamFactory::default()
            .with_route(
                "primary",
                vec![vec![Err(provider_error_with_metadata(
                    LlmFailureKind::RateLimited {
                        retry_after_ms: Some(2_000),
                    },
                    Some(429),
                    Some("rate_limit_exceeded: sk-live-secret"),
                    Some(2_000),
                ))]],
            )
            .with_route(
                "fallback",
                vec![vec![
                    Ok(LlmStreamEvent::MessageStart),
                    Ok(LlmStreamEvent::TextDelta("fallback".to_string())),
                    Ok(LlmStreamEvent::MessageEnd {
                        finish_reason: None,
                    }),
                ]],
            ),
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

    let _ = collect_stream(&driver, request).await;
    let events = sink.events();
    let route_failed = events
        .iter()
        .find(|event| event.kind == taiyi_llm_reliable::LlmFallbackEventKind::RouteFailed)
        .unwrap();

    assert_eq!(
        route_failed.stream_phase.as_deref(),
        Some("before_first_visible_event")
    );
    assert_eq!(route_failed.status, Some(429));
    assert_eq!(route_failed.retry_after_ms, Some(2_000));
    assert_eq!(
        route_failed.diagnostic_code.as_deref(),
        Some("rate_limit_exceeded")
    );
    assert!(!serde_json::to_string(route_failed)
        .unwrap()
        .contains("sk-live-secret"));
}

#[tokio::test]
async fn v043_non_text_events_prevent_retry_after_replay() {
    for first in [
        LlmStreamEvent::MessageStart,
        LlmStreamEvent::Usage(taiyi_llm_core::LlmUsage {
            input_tokens: None,
            output_tokens: None,
            total_tokens: None,
            ..Default::default()
        }),
    ] {
        let sink = Arc::new(RecordingFallbackEventSink::default());
        let driver = ReliableLlmDriverBuilder::new(PlannedStreamFactory::default().with_route(
            "primary",
            vec![vec![
                Ok(first.clone()),
                Err(provider_error_with_metadata(
                    LlmFailureKind::RateLimited {
                        retry_after_ms: Some(60_000),
                    },
                    Some(429),
                    None,
                    Some(60_000),
                )),
            ]],
        ))
        .routes(vec![LlmRoute::new("primary", "static", "test")])
        .policy(test_policy())
        .event_sink(sink.clone())
        .build()
        .unwrap();
        let events = collect_stream(&driver, empty_request()).await;
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].as_ref().unwrap(), &first);
        assert!(events[1].is_err());
        assert!(sink.events().is_empty());
    }
}
