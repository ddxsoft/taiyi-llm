use std::{pin::Pin, sync::Arc, time::Duration};

use futures_util::{stream, Stream, StreamExt};
use taiyi_llm_core::{
    LlmDriver, LlmError, LlmFailureKind, LlmRequest, LlmResponse, LlmStreamEvent,
};

use crate::{
    LlmDriverFactory, LlmFallbackEvent, LlmFallbackEventKind, LlmFallbackEventSink,
    LlmFallbackPolicy, LlmRoute, ProfileSuppressRegistry, RecordingFallbackEventSink,
};

pub struct ReliableLlmDriver<F> {
    factory: F,
    routes: Vec<LlmRoute>,
    policy: LlmFallbackPolicy,
    event_sink: Arc<dyn LlmFallbackEventSink>,
    suppress: Arc<ProfileSuppressRegistry>,
}

pub struct ReliableLlmDriverBuilder<F> {
    factory: F,
    routes: Vec<LlmRoute>,
    policy: LlmFallbackPolicy,
    event_sink: Arc<dyn LlmFallbackEventSink>,
    suppress: Arc<ProfileSuppressRegistry>,
}

impl<F> ReliableLlmDriverBuilder<F> {
    pub fn new(factory: F) -> Self {
        Self {
            factory,
            routes: Vec::new(),
            policy: LlmFallbackPolicy::default(),
            event_sink: Arc::new(RecordingFallbackEventSink::default()),
            suppress: Arc::new(ProfileSuppressRegistry::default()),
        }
    }

    pub fn routes(mut self, routes: Vec<LlmRoute>) -> Self {
        self.routes = routes;
        self
    }

    pub fn policy(mut self, policy: LlmFallbackPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn event_sink(mut self, event_sink: Arc<dyn LlmFallbackEventSink>) -> Self {
        self.event_sink = event_sink;
        self
    }

    pub fn suppress_registry(mut self, suppress: Arc<ProfileSuppressRegistry>) -> Self {
        self.suppress = suppress;
        self
    }

    pub fn build(self) -> Result<ReliableLlmDriver<F>, LlmError> {
        if self.routes.is_empty() {
            return Err(LlmError::unsupported(
                "reliable llm driver requires at least one route",
            ));
        }

        Ok(ReliableLlmDriver {
            factory: self.factory,
            routes: self.routes,
            policy: self.policy,
            event_sink: self.event_sink,
            suppress: self.suppress,
        })
    }
}

#[async_trait::async_trait]
impl<F> LlmDriver for ReliableLlmDriver<F>
where
    F: LlmDriverFactory + Clone + Send + Sync + 'static,
{
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse, LlmError> {
        let request_id = req.metadata.request_id.clone();
        let mut last_error = None;

        for route in &self.routes {
            if self.suppress.is_suppressed(&route.route_id).await {
                continue;
            }

            let driver = self.factory.build_driver(route).await?;

            for attempt in 1..=self.policy.max_attempts_per_route {
                match driver.complete(req.clone()).await {
                    Ok(response) => return Ok(response),
                    Err(error) => {
                        let kind = failure_kind(&error);
                        let credential_rotated = if kind.is_credential_rotatable() {
                            route
                                .credential_pool
                                .as_ref()
                                .and_then(|pool| pool.rotate_after_failure())
                                .is_some()
                        } else {
                            false
                        };
                        self.record_event(provider_metadata_event(
                            &error,
                            LlmFallbackEvent::new(
                            LlmFallbackEventKind::RouteFailed,
                            request_id.clone(),
                            route,
                            Some(kind.clone()),
                            Some(attempt),
                            credential_rotated,
                            ),
                        ))
                        .await;

                        let can_retry = attempt < self.policy.max_attempts_per_route
                            && self.policy.should_retry_within_route(&kind);
                        if can_retry {
                            sleep_backoff(&self.policy, attempt).await;
                            last_error = Some(error);
                            continue;
                        }

                        let should_fallback = self.policy.should_fallback(&kind);
                        last_error = Some(error);

                        if should_fallback {
                            self.suppress
                                .suppress(
                                    &route.route_id,
                                    Duration::from_millis(self.policy.suppress_ttl_ms),
                                )
                                .await;
                            break;
                        }

                        return Err(last_error.expect("error just assigned"));
                    }
                }
            }

            if let Some(next_route) = self
                .routes
                .iter()
                .skip_while(|candidate| candidate.route_id != route.route_id)
                .skip(1)
                .find(|candidate| !self.routes.is_empty() && candidate.route_id != route.route_id)
            {
                self.record_event(LlmFallbackEvent::new(
                    LlmFallbackEventKind::FallbackSelected,
                    request_id.clone(),
                    next_route,
                    None,
                    None,
                    false,
                ))
                .await;
            }
        }

        Err(last_error.unwrap_or_else(|| {
            LlmError::unsupported("all reliable llm routes are suppressed or unavailable")
        }))
    }

    fn stream(
        &self,
        req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let factory = self.factory.clone();
        let routes = self.routes.clone();
        let policy = self.policy.clone();
        let event_sink = self.event_sink.clone();
        let suppress = self.suppress.clone();

        Box::pin(
            stream::once(async move {
                collect_reliable_stream(factory, routes, policy, event_sink, suppress, req).await
            })
            .flat_map(stream::iter),
        )
    }
}

impl<F> ReliableLlmDriver<F> {
    async fn record_event(&self, event: LlmFallbackEvent) {
        let _ = self.event_sink.record(event).await;
    }
}

fn failure_kind(error: &LlmError) -> LlmFailureKind {
    match error {
        LlmError::Provider { kind, .. } => kind.clone(),
        LlmError::Unsupported { .. } => LlmFailureKind::UnsupportedFeature,
        LlmError::Cancelled { .. } => LlmFailureKind::NonRetryable,
    }
}

fn provider_metadata_event(error: &LlmError, event: LlmFallbackEvent) -> LlmFallbackEvent {
    match error {
        LlmError::Provider {
            status,
            body_excerpt,
            retry_after_ms,
            ..
        } => event.with_provider_metadata(*status, *retry_after_ms, body_excerpt.as_deref()),
        _ => event,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LlmStreamPhase {
    BeforeFirstVisibleEvent,
    AfterVisibleEvent,
    DuringToolArgumentsDelta,
    MessageEndEmitted,
}

fn next_stream_phase(_current: LlmStreamPhase, event: &LlmStreamEvent) -> LlmStreamPhase {
    match event {
        LlmStreamEvent::ToolCallArgumentsDelta { .. } => LlmStreamPhase::DuringToolArgumentsDelta,
        LlmStreamEvent::MessageEnd { .. } => LlmStreamPhase::MessageEndEmitted,
        LlmStreamEvent::MessageStart
        | LlmStreamEvent::TextDelta(_)
        | LlmStreamEvent::ThinkingDelta(_)
        | LlmStreamEvent::ToolCallStart { .. }
        | LlmStreamEvent::ToolCallEnd { .. }
        | LlmStreamEvent::Usage(_) => LlmStreamPhase::AfterVisibleEvent,
    }
}

fn stream_phase_label(phase: LlmStreamPhase) -> &'static str {
    match phase {
        LlmStreamPhase::BeforeFirstVisibleEvent => "before_first_visible_event",
        LlmStreamPhase::AfterVisibleEvent => "after_visible_event",
        LlmStreamPhase::DuringToolArgumentsDelta => "during_tool_arguments_delta",
        LlmStreamPhase::MessageEndEmitted => "message_end_emitted",
    }
}

async fn sleep_backoff(policy: &LlmFallbackPolicy, attempt: usize) {
    let delay = policy
        .base_backoff_ms
        .saturating_mul(attempt as u64)
        .min(policy.max_backoff_ms);
    if delay > 0 {
        tokio::time::sleep(Duration::from_millis(delay)).await;
    }
}

async fn collect_reliable_stream<F>(
    factory: F,
    routes: Vec<LlmRoute>,
    policy: LlmFallbackPolicy,
    event_sink: Arc<dyn LlmFallbackEventSink>,
    suppress: Arc<ProfileSuppressRegistry>,
    req: LlmRequest,
) -> Vec<Result<LlmStreamEvent, LlmError>>
where
    F: LlmDriverFactory + Clone + Send + Sync + 'static,
{
    let request_id = req.metadata.request_id.clone();
    let mut last_error = None;

    'routes: for route_index in 0..routes.len() {
        let route = &routes[route_index];
        if suppress.is_suppressed(&route.route_id).await {
            continue;
        }

        let driver = match factory.build_driver(route).await {
            Ok(driver) => driver,
            Err(error) => return vec![Err(error)],
        };

        'attempts: for attempt in 1..=policy.max_attempts_per_route {
            let mut events = Vec::new();
            let mut phase = LlmStreamPhase::BeforeFirstVisibleEvent;
            let mut provider_stream = driver.stream(req.clone());

            while let Some(item) = provider_stream.next().await {
                match item {
                    Ok(event) => {
                        phase = next_stream_phase(phase, &event);
                        events.push(Ok(event));
                    }
                    Err(error) => {
                        if phase != LlmStreamPhase::BeforeFirstVisibleEvent {
                            events.push(Err(error));
                            return events;
                        }

                        let kind = failure_kind(&error);
                        let credential_rotated = if kind.is_credential_rotatable() {
                            route
                                .credential_pool
                                .as_ref()
                                .and_then(|pool| pool.rotate_after_failure())
                                .is_some()
                        } else {
                            false
                        };
                        record_stream_event(
                            &event_sink,
                            provider_metadata_event(
                                &error,
                                LlmFallbackEvent::new(
                                    LlmFallbackEventKind::RouteFailed,
                                    request_id.clone(),
                                    route,
                                    Some(kind.clone()),
                                    Some(attempt),
                                    credential_rotated,
                                )
                                .with_stream_phase(stream_phase_label(phase)),
                            ),
                        )
                        .await;

                        let can_retry = attempt < policy.max_attempts_per_route
                            && policy.should_retry_within_route(&kind);
                        if can_retry {
                            sleep_backoff(&policy, attempt).await;
                            last_error = Some(error);
                            continue 'attempts;
                        }

                        let should_fallback = policy.should_fallback(&kind);
                        last_error = Some(error);

                        if should_fallback {
                            suppress
                                .suppress(
                                    &route.route_id,
                                    Duration::from_millis(policy.suppress_ttl_ms),
                                )
                                .await;

                            if let Some(next_route) = routes.get(route_index + 1) {
                                record_stream_event(
                                    &event_sink,
                                    LlmFallbackEvent::new(
                                        LlmFallbackEventKind::FallbackSelected,
                                        request_id.clone(),
                                        next_route,
                                        None,
                                        None,
                                        false,
                                    )
                                    .with_stream_phase(stream_phase_label(phase)),
                                )
                                .await;
                            }
                            continue 'routes;
                        }

                        return vec![Err(last_error.expect("error just assigned"))];
                    }
                }
            }

            return events;
        }
    }

    vec![Err(last_error.unwrap_or_else(|| {
        LlmError::unsupported("all reliable llm routes are suppressed or unavailable")
    }))]
}

async fn record_stream_event(
    event_sink: &Arc<dyn LlmFallbackEventSink>,
    event: LlmFallbackEvent,
) {
    let _ = event_sink.record(event).await;
}
