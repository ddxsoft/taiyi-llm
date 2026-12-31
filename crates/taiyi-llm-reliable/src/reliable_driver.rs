use std::{pin::Pin, sync::Arc, time::Duration};

use futures_util::{stream, Stream, StreamExt};
use taiyi_llm_core::{
    LlmDriver, LlmError, LlmFailureKind, LlmRequest, LlmResponse, LlmStreamEvent,
};
use taiyi_llm_observe::{
    AdvisoryCostEstimator, ExecutionEventSink, ExecutionPolicyMetadata, ObserverMode,
    RouteSelectionKind,
};

use crate::events::NoopFallbackEventSink;
use crate::observe::{CompleteObservationGuard, ExecObserver, ObservedStream, ObserverConfig};
use crate::suppress::{HalfOpenProbeGuard, RouteAvailability};
use crate::{
    BackoffStrategy, CredentialPool, CredentialRef, FallbackRevertPolicy, LlmDriverFactory,
    LlmFallbackEvent, LlmFallbackEventKind, LlmFallbackEventSink, LlmFallbackPolicy, LlmRoute,
    ProfileSuppressRegistry,
};

pub struct ReliableLlmDriver<F> {
    factory: Arc<F>,
    routes: Vec<LlmRoute>,
    policy: LlmFallbackPolicy,
    backoff_strategy: BackoffStrategy,
    half_open_probe: bool,
    event_sink: Arc<dyn LlmFallbackEventSink>,
    suppress: Arc<ProfileSuppressRegistry>,
    cooldown: Option<Arc<crate::cooldown::CredentialCooldownState>>,
    admission: Option<Arc<tokio::sync::Semaphore>>,
    observer: Option<ObserverConfig>,
}

pub struct ReliableLlmDriverBuilder<F> {
    factory: F,
    routes: Vec<LlmRoute>,
    policy: LlmFallbackPolicy,
    backoff_strategy: BackoffStrategy,
    half_open_probe: bool,
    event_sink: Arc<dyn LlmFallbackEventSink>,
    suppress: Arc<ProfileSuppressRegistry>,
    credential_cooldown: Option<crate::CredentialCooldownPolicy>,
    max_concurrent_requests: Option<usize>,
    execution_observer: Option<Arc<dyn ExecutionEventSink>>,
    observer_mode: ObserverMode,
    advisory_cost_estimator: Option<Arc<dyn AdvisoryCostEstimator>>,
    execution_policy_metadata: Option<ExecutionPolicyMetadata>,
}

impl<F> ReliableLlmDriverBuilder<F> {
    pub fn new(factory: F) -> Self {
        Self {
            factory,
            routes: Vec::new(),
            policy: LlmFallbackPolicy::default(),
            backoff_strategy: BackoffStrategy::default(),
            half_open_probe: false,
            event_sink: Arc::new(NoopFallbackEventSink),
            suppress: Arc::new(ProfileSuppressRegistry::default()),
            credential_cooldown: None,
            max_concurrent_requests: None,
            execution_observer: None,
            observer_mode: ObserverMode::BestEffort,
            advisory_cost_estimator: None,
            execution_policy_metadata: None,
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

    /// Configures retry backoff strategy within a route. Defaults to `BackoffStrategy::Linear`.
    pub fn backoff_strategy(mut self, strategy: BackoffStrategy) -> Self {
        self.backoff_strategy = strategy;
        self
    }

    /// Enables single-probe half-open recovery when a TTL suppression expires.
    /// Disabled by default.
    pub fn half_open_probe(mut self, enabled: bool) -> Self {
        self.half_open_probe = enabled;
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

    /// Attaches a full-lifecycle [`ExecutionEventSink`] observer. Disabled by default
    /// (zero overhead when unset).
    pub fn execution_observer(mut self, sink: Arc<dyn ExecutionEventSink>) -> Self {
        self.execution_observer = Some(sink);
        self
    }

    /// Configures failure handling for [`Self::execution_observer`]. Defaults to
    /// [`ObserverMode::BestEffort`].
    pub fn observer_mode(mut self, mode: ObserverMode) -> Self {
        self.observer_mode = mode;
        self
    }

    /// Attaches an optional advisory cost estimator used when emitting completed
    /// execution events with `LlmUsage`.
    pub fn advisory_cost_estimator(mut self, estimator: Arc<dyn AdvisoryCostEstimator>) -> Self {
        self.advisory_cost_estimator = Some(estimator);
        self
    }

    /// Attaches static policy provenance metadata to emitted execution events.
    pub fn execution_policy_metadata(mut self, metadata: ExecutionPolicyMetadata) -> Self {
        self.execution_policy_metadata = Some(metadata);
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

        self.backoff_strategy.validate()?;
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
        let observer = self.execution_observer.map(|sink| ObserverConfig {
            sink,
            mode: self.observer_mode,
            cost_estimator: self.advisory_cost_estimator,
            policy_metadata: self.execution_policy_metadata,
            max_concurrent_requests: self.max_concurrent_requests,
        });
        Ok(ReliableLlmDriver {
            factory: Arc::new(self.factory),
            routes: self.routes,
            policy: self.policy,
            backoff_strategy: self.backoff_strategy,
            half_open_probe: self.half_open_probe,
            event_sink: self.event_sink,
            suppress: self.suppress,
            cooldown,
            admission,
            observer,
        })
    }
}

#[async_trait::async_trait]
impl<F> LlmDriver for ReliableLlmDriver<F>
where
    F: LlmDriverFactory + Clone + Send + Sync + 'static,
{
    async fn complete(&self, mut req: LlmRequest) -> Result<LlmResponse, LlmError> {
        let observer = self.observer.as_ref().map(|config| {
            ExecObserver::new(
                config.clone(),
                &req.metadata,
                false,
                self.routes.len(),
                self.policy.max_attempts_per_route,
            )
        });
        if let Some(cancel) = &req.metadata.cancellation {
            if let Some(obs) = observer {
                let reason = cancel
                    .reason
                    .clone()
                    .or_else(|| Some("request cancelled".to_string()));
                obs.emit_started()?;
                obs.emit_cancelled(reason)?;
            }
            return Err(LlmError::cancelled("request cancelled"));
        }
        if let Some(obs) = &observer {
            obs.emit_started()?;
        }
        let _drop_guard = CompleteObservationGuard::new(observer.clone());
        let timeout_ms = req.metadata.total_timeout_ms.take();
        let mut admission_rejected = false;
        let outcome = crate::deadline::complete_with_deadline(timeout_ms, async {
            let _permit = match crate::admission::try_admit(self.admission.as_ref()) {
                Ok(permit) => permit,
                Err(err) => {
                    admission_rejected = true;
                    return Err(err);
                }
            };
            let mut run = Run::new(self.clone_runtime(), req, observer.clone());
            loop {
                let driver = run.driver().await?;
                let attempt_req = run.take_or_clone_req();
                match driver.complete(attempt_req).await {
                    Ok(response) => {
                        run.mark_route_succeeded();
                        return Ok(response);
                    }
                    Err(error) => run.fail(error, None).await?,
                }
            }
        })
        .await;

        match outcome {
            Ok(response) => {
                if let Some(obs) = &observer {
                    obs.emit_attempt_and_execution_succeeded(
                        response.finish_reason.clone(),
                        response.usage.clone(),
                    )?;
                }
                Ok(response)
            }
            Err(error) => {
                if let Some(obs) = &observer {
                    if !obs.is_completed() {
                        match &error {
                            LlmError::DeadlineExceeded { timeout_ms } => {
                                obs.emit_deadline_exceeded(*timeout_ms)?;
                            }
                            LlmError::Cancelled { message } => {
                                obs.emit_cancelled(Some(message.clone()))?;
                            }
                            _ if admission_rejected => {
                                obs.emit_admission_rejected()?;
                            }
                            _ => {
                                obs.emit_execution_failed(&error)?;
                            }
                        }
                    }
                }
                Err(error)
            }
        }
    }

    fn stream(
        &self,
        mut req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        if let Some(cancel) = &req.metadata.cancellation {
            let cancelled_stream: ProviderStream = Box::pin(stream::once(async {
                Err(LlmError::cancelled("request cancelled"))
            }));
            return match self.observer.as_ref() {
                Some(config) => {
                    let obs = ExecObserver::new(
                        config.clone(),
                        &req.metadata,
                        true,
                        self.routes.len(),
                        self.policy.max_attempts_per_route,
                    );
                    ObservedStream::wrap_pre_cancelled(cancelled_stream, obs, cancel.reason.clone())
                }
                None => cancelled_stream,
            };
        }
        let observer = self.observer.as_ref().map(|config| {
            ExecObserver::new(
                config.clone(),
                &req.metadata,
                true,
                self.routes.len(),
                self.policy.max_attempts_per_route,
            )
        });
        let timeout_ms = req.metadata.total_timeout_ms.take();
        let state = StreamRun {
            run: Run::streaming(self.clone_runtime(), req, observer.clone()),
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
                        Ok(driver) => {
                            let attempt_req = state.run.take_or_clone_req();
                            state.upstream = Some(driver.stream(attempt_req));
                        }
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
                        state.run.mark_route_succeeded();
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
                            if matches!(
                                error,
                                LlmError::Cancelled { .. } | LlmError::DeadlineExceeded { .. }
                            ) {
                                state.done = true;
                                return Some((Err(error), state));
                            }
                            let cooldown_ms = state.run.record_credential_failure(&error);
                            if let Err(audit_err) = state.run.observe_post_visible_stream_failure(
                                &error,
                                state.phase,
                                cooldown_ms,
                            ) {
                                state.done = true;
                                return Some((Err(audit_err), state));
                            }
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
        let deadlined = crate::deadline::stream_with_deadline(admitted, timeout_ms);
        match observer {
            Some(obs) => ObservedStream::wrap(deadlined, obs),
            None => deadlined,
        }
    }
}

impl<F: Clone> ReliableLlmDriver<F> {
    fn clone_runtime(&self) -> Self {
        Self {
            factory: self.factory.clone(),
            routes: self.routes.clone(),
            policy: self.policy.clone(),
            backoff_strategy: self.backoff_strategy.clone(),
            half_open_probe: self.half_open_probe,
            event_sink: self.event_sink.clone(),
            suppress: self.suppress.clone(),
            cooldown: self.cooldown.clone(),
            admission: self.admission.clone(),
            observer: self.observer.clone(),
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
    req: Option<LlmRequest>,
    request_id: Option<String>,
    cancelled: bool,
    single_shot: bool,
    index: usize,
    attempt: usize,
    selected: bool,
    credential: Option<CredentialRef>,
    attempt_credential_rotated: bool,
    active_probe: Option<HalfOpenProbeGuard>,
    last_error: Option<LlmError>,
    cooldown_error: Option<LlmError>,
    fallback: bool,
    streaming: bool,
    observer: Option<ExecObserver>,
}
impl<F: LlmDriverFactory> Run<F> {
    fn new(runtime: ReliableLlmDriver<F>, req: LlmRequest, observer: Option<ExecObserver>) -> Self {
        let single_shot = runtime.routes.len() == 1 && runtime.policy.max_attempts_per_route == 1;
        let request_id = req.metadata.request_id.clone();
        let cancelled = req.metadata.cancellation.is_some();
        Self {
            runtime,
            req: Some(req),
            request_id,
            cancelled,
            single_shot,
            index: 0,
            attempt: 1,
            selected: false,
            credential: None,
            attempt_credential_rotated: false,
            active_probe: None,
            last_error: None,
            cooldown_error: None,
            fallback: false,
            streaming: false,
            observer,
        }
    }
    fn take_or_clone_req(&mut self) -> LlmRequest {
        if self.single_shot {
            self.req
                .take()
                .expect("single-shot request is consumed once")
        } else {
            self.req
                .as_ref()
                .expect("request retained for retries")
                .clone()
        }
    }
    fn mark_route_succeeded(&mut self) {
        if let Some(probe) = self.active_probe.take() {
            probe.mark_succeeded();
        }
    }
    fn streaming(
        runtime: ReliableLlmDriver<F>,
        req: LlmRequest,
        observer: Option<ExecObserver>,
    ) -> Self {
        let mut run = Self::new(runtime, req, observer);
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
    fn record_credential_failure(&self, error: &LlmError) -> Option<u64> {
        match (
            &self.runtime.cooldown,
            &self.runtime.routes[self.index].credential_pool,
            &self.credential,
        ) {
            (Some(state), Some(pool), Some(reference)) => {
                state.record_failure_ms(self.index, pool, reference, error)
            }
            _ => None,
        }
    }
    fn observe_post_visible_stream_failure(
        &self,
        error: &LlmError,
        phase: LlmStreamPhase,
        cooldown_ms: Option<u64>,
    ) -> Result<(), LlmError> {
        let Some(obs) = &self.observer else {
            return Ok(());
        };
        let route = &self.runtime.routes[self.index];
        obs.emit_attempt_failed(
            route,
            self.attempt,
            error,
            Some(stream_phase_label(phase)),
            false,
        )?;
        if let Some(ms) = cooldown_ms {
            obs.emit_credential_cooled(route, ms, failure_kind(error))?;
        }
        Ok(())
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
        self.active_probe = None;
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
        if self.cancelled {
            return Err(LlmError::Cancelled {
                message: "request cancelled".into(),
            });
        }
        loop {
            if !self.selected {
                let mut acquired_probe = None;
                while let Some(route) = self.runtime.routes.get(self.index) {
                    match self
                        .runtime
                        .suppress
                        .try_acquire_route(&route.route_id, self.runtime.half_open_probe)
                    {
                        RouteAvailability::Available => break,
                        RouteAvailability::Probe(guard) => {
                            acquired_probe = Some(guard);
                            break;
                        }
                        RouteAvailability::Suppressed => {
                            self.index += 1;
                        }
                    }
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
                            drop(acquired_probe);
                            self.skip_cooling_route(ms);
                            continue;
                        }
                        Err(None) => {
                            unreachable!("nonempty pool without exclusion has a cooldown hint")
                        }
                    };
                }
                self.active_probe = acquired_probe;
                if let Some(obs) = &self.observer {
                    let selection_reason = if self.active_probe.is_some() {
                        RouteSelectionKind::HalfOpenProbe
                    } else if self.fallback || self.index > 0 {
                        RouteSelectionKind::Fallback
                    } else {
                        RouteSelectionKind::Primary
                    };
                    obs.emit_route_selected(route, selection_reason)?;
                }
                if self.fallback {
                    let mut event = LlmFallbackEvent::new(
                        LlmFallbackEventKind::FallbackSelected,
                        self.request_id.clone(),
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
                self.attempt_credential_rotated = false;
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
            if let Some(obs) = &self.observer {
                obs.emit_attempt_started(
                    &self.runtime.routes[self.index],
                    self.attempt,
                    self.attempt_credential_rotated,
                )?;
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
        let cooldown_ms = self.record_credential_failure(&error);
        let credential_managed = cooldown_ms.is_some();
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
            self.runtime.backoff_strategy.compute_delay_ms(
                policy,
                self.attempt,
                retry_after_hint_ms(&error),
                crate::policy::next_jitter_u64(),
            )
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
        if let Some(obs) = &self.observer {
            obs.emit_attempt_failed(
                route,
                self.attempt,
                &error,
                phase.map(stream_phase_label),
                rotated,
            )?;
            if let Some(ms) = cooldown_ms {
                obs.emit_credential_cooled(route, ms, kind.clone())?;
            }
        }
        let mut event = provider_metadata_event(
            &error,
            LlmFallbackEvent::new(
                LlmFallbackEventKind::RouteFailed,
                self.request_id.clone(),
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
            self.attempt_credential_rotated = rotated;
            self.last_error = Some(error);
            return Ok(());
        }
        if !policy.should_fallback(&kind) {
            self.active_probe = None;
            return Err(error);
        }
        let suppress_on_probe =
            self.active_probe.is_some() && !credential_managed && should_suppress_route(&kind);
        if (!credential_managed && !wait_exceeds_limit && should_suppress_route(&kind))
            || suppress_on_probe
        {
            let ttl = match policy.revert_policy {
                FallbackRevertPolicy::ManualOnly => None,
                FallbackRevertPolicy::AfterTtlMs(ttl) => {
                    Some(Duration::from_millis(ttl.max(policy.suppress_ttl_ms)))
                }
            };
            if let Some(probe) = self.active_probe.take() {
                probe.mark_failed_resuppress(ttl);
            } else {
                match ttl {
                    None => self.runtime.suppress.suppress_manual(&route.route_id).await,
                    Some(duration) => {
                        self.runtime
                            .suppress
                            .suppress(&route.route_id, duration)
                            .await
                    }
                }
            }
        } else {
            self.active_probe = None;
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
        LlmError::Provider(provider) => provider.kind.clone(),
        LlmError::Unsupported { .. } => LlmFailureKind::UnsupportedFeature,
        LlmError::Cancelled { .. } => LlmFailureKind::NonRetryable,
        LlmError::DeadlineExceeded { .. } => LlmFailureKind::NonRetryable,
    }
}

fn provider_metadata_event(error: &LlmError, event: LlmFallbackEvent) -> LlmFallbackEvent {
    match error {
        LlmError::Provider(provider) => event.with_provider_metadata(
            provider.status,
            provider.retry_after_ms,
            provider.body_excerpt.as_deref(),
        ),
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

pub(crate) fn stream_phase_after_event(event: &LlmStreamEvent) -> &'static str {
    stream_phase_label(next_stream_phase(
        LlmStreamPhase::BeforeFirstVisibleEvent,
        event,
    ))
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
    error.retry_after_ms().filter(|ms| *ms > 0)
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
        LlmRequest::default()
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
        let mut run = Run::new(runtime, request(), None);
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
            Err(LlmError::Provider(err)) if err.retry_after_ms == Some(1_000)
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
        let mut run = Run::new(runtime, request(), None);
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
