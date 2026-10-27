use std::{pin::Pin, sync::Arc, time::Duration};

use futures_util::{stream, Stream, StreamExt};
use taiyi_llm_core::{
    LlmDriver, LlmError, LlmFailureKind, LlmRequest, LlmResponse, LlmStreamEvent,
};

use crate::events::NoopFallbackEventSink;
use crate::{
    CredentialPool, CredentialRef, FallbackRevertPolicy, LlmDriverFactory, LlmFallbackEvent,
    LlmFallbackEventKind, LlmFallbackEventSink, LlmFallbackPolicy, LlmRoute,
    ProfileSuppressRegistry,
};

pub struct ReliableLlmDriver<F> {
    factory: Arc<F>,
    routes: Vec<LlmRoute>,
    policy: LlmFallbackPolicy,
    event_sink: Arc<dyn LlmFallbackEventSink>,
    suppress: Arc<ProfileSuppressRegistry>,
    cooldown: Option<Arc<crate::cooldown::CredentialCooldownState>>,
    admission: Option<Arc<tokio::sync::Semaphore>>,
}

pub struct ReliableLlmDriverBuilder<F> {
    factory: F,
    routes: Vec<LlmRoute>,
    policy: LlmFallbackPolicy,
    event_sink: Arc<dyn LlmFallbackEventSink>,
    suppress: Arc<ProfileSuppressRegistry>,
    credential_cooldown: Option<crate::CredentialCooldownPolicy>,
    max_concurrent_requests: Option<usize>,
}

impl<F> ReliableLlmDriverBuilder<F> {
    pub fn new(factory: F) -> Self {
        Self {
            factory,
            routes: Vec::new(),
            policy: LlmFallbackPolicy::default(),
            event_sink: Arc::new(NoopFallbackEventSink),
            suppress: Arc::new(ProfileSuppressRegistry::default()),
            credential_cooldown: None,
            max_concurrent_requests: None,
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

    /// Enables driver-local credential cooldown. Disabled unless explicitly set.
    pub fn credential_cooldown(mut self, policy: crate::CredentialCooldownPolicy) -> Self {
        self.credential_cooldown = Some(policy);
        self
    }

    /// Limits complete calls and consumed streams together. Disabled unless set.
    /// A full driver rejects immediately; retries and fallback keep one permit.
    /// Streams acquire on first poll and hold capacity while consumption is paused.
    /// Build rejects values outside `1..=tokio::sync::Semaphore::MAX_PERMITS`;
    /// repeated settings use the last value. Independent builds have separate limits.
    pub fn max_concurrent_requests(mut self, limit: usize) -> Self {
        self.max_concurrent_requests = Some(limit);
        self
    }

    pub fn build(self) -> Result<ReliableLlmDriver<F>, LlmError> {
        if self.policy.max_attempts_per_route == 0 {
            return Err(LlmError::unsupported(
                "max_attempts_per_route must be greater than zero",
            ));
        }
        if self.routes.is_empty() {
            return Err(LlmError::unsupported(
                "reliable llm driver requires at least one route",
            ));
        }

        if let Some(policy) = &self.credential_cooldown {
            policy.validate()?;
        }
        let cooldown = self.credential_cooldown.map(|policy| {
            Arc::new(crate::cooldown::CredentialCooldownState::new(
                policy,
                &self.routes,
            ))
        });
        let admission = crate::admission::new_limiter(self.max_concurrent_requests)?;
        Ok(ReliableLlmDriver {
            factory: Arc::new(self.factory),
            routes: self.routes,
            policy: self.policy,
            event_sink: self.event_sink,
            suppress: self.suppress,
            cooldown,
            admission,
        })
    }
}

#[async_trait::async_trait]
impl<F> LlmDriver for ReliableLlmDriver<F>
where
    F: LlmDriverFactory + Clone + Send + Sync + 'static,
{
    async fn complete(&self, mut req: LlmRequest) -> Result<LlmResponse, LlmError> {
        if req.metadata.cancellation.is_some() {
            return Err(LlmError::cancelled("request cancelled"));
        }
        let timeout_ms = req.metadata.total_timeout_ms.take();
        crate::deadline::complete_with_deadline(timeout_ms, async {
            let _permit = crate::admission::try_admit(self.admission.as_ref())?;
            let mut run = Run::new(self.clone_runtime(), req);
            loop {
                let driver = run.driver().await?;
                match driver.complete(run.req.clone()).await {
                    Ok(response) => return Ok(response),
                    Err(error) => run.fail(error, None).await?,
                }
            }
        })
        .await
    }

    fn stream(
        &self,
        mut req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        if req.metadata.cancellation.is_some() {
            return Box::pin(stream::once(async {
                Err(LlmError::cancelled("request cancelled"))
            }));
        }
        let timeout_ms = req.metadata.total_timeout_ms.take();
        let state = StreamRun {
            run: Run::streaming(self.clone_runtime(), req),
            upstream: None,
            phase: LlmStreamPhase::BeforeFirstVisibleEvent,
            saw_end: false,
            done: false,
        };
        let inner: ProviderStream = Box::pin(stream::unfold(state, |mut state| async move {
            if state.done {
                return None;
            }
            loop {
                if state.upstream.is_none() {
                    match state.run.driver().await {
                        Ok(driver) => state.upstream = Some(driver.stream(state.run.req.clone())),
                        Err(error) => {
                            state.done = true;
                            return Some((Err(error), state));
                        }
                    }
                }
                match state
                    .upstream
                    .as_mut()
                    .expect("upstream initialized")
                    .next()
                    .await
                {
                    Some(Ok(event)) => {
                        state.saw_end |= matches!(event, LlmStreamEvent::MessageEnd { .. });
                        state.phase = next_stream_phase(state.phase, &event);
                        return Some((Ok(event), state));
                    }
                    None if state.saw_end => return None,
                    item => {
                        let error = match item {
                            Some(Err(error)) => error,
                            None => LlmError::provider(
                                LlmFailureKind::Transient,
                                None,
                                None,
                                None,
                                Some("provider stream ended before MessageEnd".into()),
                                None,
                            ),
                            Some(Ok(_)) => unreachable!(),
                        };
                        // Drop the HTTP stream before backoff or fallback.
                        state.upstream = None;
                        if state.phase != LlmStreamPhase::BeforeFirstVisibleEvent {
                            state.run.record_credential_failure(&error);
                            state.done = true;
                            return Some((Err(error), state));
                        }
                        if let Err(error) = state.run.fail(error, Some(state.phase)).await {
                            state.done = true;
                            return Some((Err(error), state));
                        }
                    }
                }
            }
        }));
        let admitted = crate::admission::stream_with_admission(inner, self.admission.clone());
        crate::deadline::stream_with_deadline(admitted, timeout_ms)
    }
}

impl<F: Clone> ReliableLlmDriver<F> {
    fn clone_runtime(&self) -> Self {
        Self {
            factory: self.factory.clone(),
            routes: self.routes.clone(),
            policy: self.policy.clone(),
            event_sink: self.event_sink.clone(),
            suppress: self.suppress.clone(),
            cooldown: self.cooldown.clone(),
            admission: self.admission.clone(),
        }
    }
}

type ProviderStream = Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>>;
struct StreamRun<F> {
    run: Run<F>,
    upstream: Option<ProviderStream>,
    phase: LlmStreamPhase,
    saw_end: bool,
    done: bool,
}

/// One execution's route/credential lease, shared by complete and stream paths.
struct Run<F> {
    runtime: ReliableLlmDriver<F>,
    req: LlmRequest,
    index: usize,
    attempt: usize,
    selected: bool,
    credential: Option<CredentialRef>,
    last_error: Option<LlmError>,
    cooldown_error: Option<LlmError>,
    fallback: bool,
    streaming: bool,
}
impl<F: LlmDriverFactory> Run<F> {
    fn new(runtime: ReliableLlmDriver<F>, req: LlmRequest) -> Self {
        Self {
            runtime,
            req,
            index: 0,
            attempt: 1,
            selected: false,
            credential: None,
            last_error: None,
            cooldown_error: None,
            fallback: false,
            streaming: false,
        }
    }
    fn streaming(runtime: ReliableLlmDriver<F>, req: LlmRequest) -> Self {
        let mut run = Self::new(runtime, req);
        run.streaming = true;
        run
    }
    fn phase(&self) -> Option<LlmStreamPhase> {
        self.streaming
            .then_some(LlmStreamPhase::BeforeFirstVisibleEvent)
    }
    fn selection_phase(&self) -> Option<&'static str> {
        self.phase().map(stream_phase_label)
    }
    fn select_credential(
        &self,
        exclude: Option<&CredentialRef>,
    ) -> Result<Option<CredentialRef>, Option<u64>> {
        let Some(pool) = self.runtime.routes[self.index]
            .credential_pool
            .as_ref()
            .filter(|pool| !pool.is_empty())
        else {
            return Ok(None);
        };
        if let Some(cooldown) = &self.runtime.cooldown {
            return match cooldown.select(self.index, pool, exclude) {
                crate::cooldown::CooldownSelection::Ready(reference) => Ok(Some(reference)),
                crate::cooldown::CooldownSelection::Unavailable { retry_after_ms } => {
                    Err(retry_after_ms)
                }
            };
        }
        match exclude {
            None => Ok(pool.next_ref()),
            Some(current) => pool.next_different(current).map(Some).ok_or(None),
        }
    }
    fn record_credential_failure(&self, error: &LlmError) -> bool {
        match (
            &self.runtime.cooldown,
            &self.runtime.routes[self.index].credential_pool,
            &self.credential,
        ) {
            (Some(state), Some(pool), Some(reference)) => {
                state.record_failure(self.index, pool, reference, error)
            }
            _ => false,
        }
    }
    fn skip_cooling_route(&mut self, retry_after_ms: u64) {
        let route = &self.runtime.routes[self.index];
        if self.cooldown_error.is_none() {
            self.cooldown_error = Some(LlmError::provider(
                LlmFailureKind::RateLimited {
                    retry_after_ms: Some(retry_after_ms),
                },
                Some(route.provider_id.clone()),
                Some(route.model.clone()),
                None,
                Some("credential_cooldown_active".into()),
                Some(retry_after_ms),
            ));
        }
        self.index += 1;
        self.selected = false;
        self.credential = None;
        self.fallback = true;
    }
    fn refresh_cooled_credential(&mut self) -> Option<u64> {
        let must_refresh = match (
            &self.runtime.cooldown,
            &self.runtime.routes[self.index].credential_pool,
            &self.credential,
        ) {
            (Some(state), Some(pool), Some(reference)) => {
                state.is_cooling(self.index, pool, reference)
            }
            _ => false,
        };
        if must_refresh {
            match self.select_credential(None) {
                Ok(reference) => self.credential = reference,
                Err(Some(ms)) => return Some(ms),
                Err(None) => unreachable!("nonempty pool without exclusion has a cooldown hint"),
            }
        }
        None
    }

    async fn driver(&mut self) -> Result<Arc<dyn LlmDriver>, LlmError> {
        if self.req.metadata.cancellation.is_some() {
            return Err(LlmError::Cancelled {
                message: "request cancelled".into(),
            });
        }
        loop {
            if !self.selected {
                while let Some(route) = self.runtime.routes.get(self.index) {
                    if !self.runtime.suppress.is_suppressed(&route.route_id).await {
                        break;
                    }
                    self.index += 1;
                }
                let Some(route) = self.runtime.routes.get(self.index) else {
                    return Err(self
                        .last_error
                        .take()
                        .or_else(|| self.cooldown_error.take())
                        .unwrap_or_else(|| {
                            LlmError::unsupported(
                                "all reliable llm routes are suppressed or unavailable",
                            )
                        }));
                };
                if self.runtime.cooldown.is_some() {
                    self.credential = match self.select_credential(None) {
                        Ok(reference) => reference,
                        Err(Some(ms)) => {
                            self.skip_cooling_route(ms);
                            continue;
                        }
                        Err(None) => {
                            unreachable!("nonempty pool without exclusion has a cooldown hint")
                        }
                    };
                }
                if self.fallback {
                    let mut event = LlmFallbackEvent::new(
                        LlmFallbackEventKind::FallbackSelected,
                        self.req.metadata.request_id.clone(),
                        route,
                        None,
                        None,
                        false,
                    );
                    if let Some(phase) = self.selection_phase() {
                        event = event.with_stream_phase(phase);
                    }
                    let _ = self.runtime.event_sink.record(event).await;
                }
                if self.runtime.cooldown.is_none() {
                    self.credential = route
                        .credential_pool
                        .as_ref()
                        .and_then(CredentialPool::next_ref);
                }
                self.attempt = 1;
                self.selected = true;
            }
            if let Some(ms) = self.refresh_cooled_credential() {
                self.skip_cooling_route(ms);
                continue;
            }
            let mut pinned = self.runtime.routes[self.index].clone();
            if let Some(credential) = &self.credential {
                pinned.credential_pool = Some(CredentialPool::new(vec![credential.clone()]));
            }
            match self.runtime.factory.build_driver(&pinned).await {
                Ok(driver) => return Ok(driver),
                Err(error) => self.fail(error, self.phase()).await?,
            }
        }
    }
    async fn fail(
        &mut self,
        error: LlmError,
        phase: Option<LlmStreamPhase>,
    ) -> Result<(), LlmError> {
        if matches!(
            error,
            LlmError::Cancelled { .. } | LlmError::DeadlineExceeded { .. }
        ) {
            return Err(error);
        }
        let credential_managed = self.record_credential_failure(&error);
        let route = &self.runtime.routes[self.index];
        let policy = &self.runtime.policy;
        let kind = failure_kind(&error);
        let budget = self.attempt < policy.max_attempts_per_route;
        let rotation_possible = budget
            && kind.is_credential_rotatable()
            && self.credential.as_ref().is_some_and(|current| {
                route
                    .credential_pool
                    .as_ref()
                    .is_some_and(|pool| pool.has_different(current))
            });
        let retry_eligible =
            budget && (rotation_possible || policy.should_retry_within_route(&kind));
        let delay = if retry_eligible {
            retry_delay_ms(policy, self.attempt, retry_after_hint_ms(&error))
        } else {
            None
        };
        let wait_exceeds_limit = retry_eligible && delay.is_none();
        let next = if rotation_possible && !wait_exceeds_limit {
            self.credential
                .as_ref()
                .and_then(|current| self.select_credential(Some(current)).ok().flatten())
        } else {
            None
        };
        let rotated = next.is_some();
        let mut event = provider_metadata_event(
            &error,
            LlmFallbackEvent::new(
                LlmFallbackEventKind::RouteFailed,
                self.req.metadata.request_id.clone(),
                route,
                Some(kind.clone()),
                Some(self.attempt),
                rotated,
            ),
        );
        if let Some(phase) = phase {
            event = event.with_stream_phase(stream_phase_label(phase));
        }
        let _ = self.runtime.event_sink.record(event).await;
        if retry_eligible
            && !wait_exceeds_limit
            && (rotated || (!credential_managed && policy.should_retry_within_route(&kind)))
        {
            if let Some(next) = next {
                self.credential = Some(next);
            }
            let delay = delay.expect("eligible retry has an allowed delay");
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            self.attempt += 1;
            self.last_error = Some(error);
            return Ok(());
        }
        if !policy.should_fallback(&kind) {
            return Err(error);
        }
        if !credential_managed && !wait_exceeds_limit && should_suppress_route(&kind) {
            match policy.revert_policy {
                FallbackRevertPolicy::ManualOnly => {
                    self.runtime.suppress.suppress_manual(&route.route_id).await
                }
                FallbackRevertPolicy::AfterTtlMs(ttl) => {
                    self.runtime
                        .suppress
                        .suppress(
                            &route.route_id,
                            Duration::from_millis(ttl.max(policy.suppress_ttl_ms)),
                        )
                        .await
                }
            }
        }
        self.last_error = Some(error);
        self.index += 1;
        self.selected = false;
        self.fallback = true;
        Ok(())
    }
}

fn should_suppress_route(kind: &LlmFailureKind) -> bool {
    matches!(
        kind,
        LlmFailureKind::AuthMissing
            | LlmFailureKind::AuthRejected
            | LlmFailureKind::QuotaExceeded
            | LlmFailureKind::Transient
            | LlmFailureKind::ProviderOverloaded
            | LlmFailureKind::RateLimited { .. }
    )
}

fn failure_kind(error: &LlmError) -> LlmFailureKind {
    match error {
        LlmError::Provider { kind, .. } => kind.clone(),
        LlmError::Unsupported { .. } => LlmFailureKind::UnsupportedFeature,
        LlmError::Cancelled { .. } => LlmFailureKind::NonRetryable,
        LlmError::DeadlineExceeded { .. } => LlmFailureKind::NonRetryable,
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

pub(crate) fn retry_after_hint_ms(error: &LlmError) -> Option<u64> {
    let LlmError::Provider {
        kind,
        retry_after_ms,
        ..
    } = error
    else {
        return None;
    };
    let nested = match kind {
        LlmFailureKind::RateLimited { retry_after_ms } => *retry_after_ms,
        _ => None,
    };
    (*retry_after_ms)
        .into_iter()
        .chain(nested)
        .max()
        .filter(|ms| *ms > 0)
}

fn retry_delay_ms(policy: &LlmFallbackPolicy, attempt: usize, hint: Option<u64>) -> Option<u64> {
    if hint.is_some_and(|ms| ms > policy.max_backoff_ms) {
        return None;
    }
    let local = policy
        .base_backoff_ms
        .saturating_mul(attempt as u64)
        .min(policy.max_backoff_ms);
    Some(local.max(hint.unwrap_or(0)))
}

#[cfg(test)]
mod cooldown_admission_tests {
    use super::*;
    use crate::CredentialCooldownPolicy;

    #[derive(Clone)]
    struct NeverFactory;
    #[async_trait::async_trait]
    impl LlmDriverFactory for NeverFactory {
        async fn build_driver(&self, _: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
            panic!("cooled route must not call factory")
        }
    }
    fn request() -> LlmRequest {
        LlmRequest {
            messages: vec![],
            system: None,
            tools: vec![],
            response_format: None,
            temperature: None,
            max_tokens: None,
            metadata: Default::default(),
        }
    }
    #[tokio::test(start_paused = true)]
    async fn v045_rechecks_candidate_before_factory() {
        let b = CredentialRef::Env { name: "B".into() };
        let pool = CredentialPool::new(vec![b.clone()]);
        let runtime = ReliableLlmDriverBuilder::new(NeverFactory)
            .routes(vec![
                LlmRoute::new("p", "p", "m").with_credential_pool(pool.clone())
            ])
            .credential_cooldown(CredentialCooldownPolicy {
                rate_limit_cooldown_ms: 1_000,
                auth_rejected_cooldown_ms: 2_000,
            })
            .build()
            .unwrap();
        let mut run = Run::new(runtime, request());
        run.credential = Some(b.clone());
        run.selected = true;
        let error = LlmError::provider(
            LlmFailureKind::RateLimited {
                retry_after_ms: None,
            },
            None,
            None,
            None,
            None,
            None,
        );
        run.runtime
            .cooldown
            .as_ref()
            .unwrap()
            .record_failure(0, &pool, &b, &error);
        assert_eq!(run.refresh_cooled_credential(), Some(1_000));
        assert!(matches!(
            run.driver().await,
            Err(LlmError::Provider {
                retry_after_ms: Some(1_000),
                ..
            })
        ));
    }
    #[tokio::test(start_paused = true)]
    async fn v045_rechecks_and_replaces_candidate() {
        let b = CredentialRef::Env { name: "B".into() };
        let c = CredentialRef::Env { name: "C".into() };
        let pool = CredentialPool::new(vec![b.clone(), c.clone()]);
        let runtime = ReliableLlmDriverBuilder::new(NeverFactory)
            .routes(vec![
                LlmRoute::new("p", "p", "m").with_credential_pool(pool.clone())
            ])
            .credential_cooldown(CredentialCooldownPolicy::default())
            .build()
            .unwrap();
        let mut run = Run::new(runtime, request());
        run.credential = Some(b.clone());
        run.selected = true;
        let error = LlmError::provider(
            LlmFailureKind::RateLimited {
                retry_after_ms: None,
            },
            None,
            None,
            None,
            None,
            None,
        );
        run.runtime
            .cooldown
            .as_ref()
            .unwrap()
            .record_failure(0, &pool, &b, &error);
        assert_eq!(run.refresh_cooled_credential(), None);
        assert_eq!(run.credential, Some(c));
    }
}
