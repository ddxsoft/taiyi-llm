use std::{
    collections::BTreeMap,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
};

use futures_util::Stream;
use taiyi_llm_core::{
    LlmError, LlmFailureKind, LlmFinishReason, LlmRequestMetadata, LlmStreamEvent, LlmUsage,
};
use taiyi_llm_observe::{
    current_unix_ms, emit_with_mode, generate_execution_id, AdvisoryCostEstimator,
    AdvisoryCostSummary, ExecutionEvent, ExecutionEventKind, ExecutionEventSink, ExecutionOutcome,
    ExecutionPolicyMetadata, ObserverMode, RouteSelectionKind,
};
use tokio::time::Instant;

use crate::{deadline::EventStream, events::diagnostic_code_from_excerpt, LlmRoute};

#[derive(Clone)]
pub(crate) struct ObserverConfig {
    pub sink: Arc<dyn ExecutionEventSink>,
    pub mode: ObserverMode,
    pub cost_estimator: Option<Arc<dyn AdvisoryCostEstimator>>,
    pub policy_metadata: Option<ExecutionPolicyMetadata>,
    pub max_concurrent_requests: Option<usize>,
}

#[derive(Clone)]
pub(crate) struct ExecObserver {
    state: Arc<Mutex<ExecObserverState>>,
}

struct ExecObserverState {
    config: ObserverConfig,
    execution_id: String,
    parent_execution_id: Option<String>,
    request_id: Option<String>,
    tags: BTreeMap<String, String>,
    streaming: bool,
    route_count: usize,
    max_attempts_per_route: usize,
    started: bool,
    completed: bool,
    sequence: u64,
    exec_start: Option<Instant>,
    attempt_start: Option<Instant>,
    active_route: Option<(String, String, String)>,
    active_attempt: Option<usize>,
    total_attempts: usize,
    ttft_ms: Option<u64>,
    latest_usage: Option<LlmUsage>,
    latest_stream_phase: Option<&'static str>,
}

impl ExecObserver {
    pub(crate) fn new(
        config: ObserverConfig,
        metadata: &LlmRequestMetadata,
        streaming: bool,
        route_count: usize,
        max_attempts_per_route: usize,
    ) -> Self {
        let execution_id = metadata
            .execution_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .unwrap_or_else(generate_execution_id);

        Self {
            state: Arc::new(Mutex::new(ExecObserverState {
                config,
                execution_id,
                parent_execution_id: metadata.parent_execution_id.clone(),
                request_id: metadata.request_id.clone(),
                tags: metadata.tags.clone(),
                streaming,
                route_count,
                max_attempts_per_route,
                started: false,
                completed: false,
                sequence: 0,
                exec_start: None,
                attempt_start: None,
                active_route: None,
                active_attempt: None,
                total_attempts: 0,
                ttft_ms: None,
                latest_usage: None,
                latest_stream_phase: streaming.then_some("before_first_visible_event"),
            })),
        }
    }

    pub(crate) fn is_started(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).started
    }

    pub(crate) fn is_completed(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .completed
    }

    pub(crate) fn total_attempts(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_attempts
    }

    pub(crate) fn has_admission_limit(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .config
            .max_concurrent_requests
            .is_some()
    }

    pub(crate) fn emit_started(&self) -> Result<(), LlmError> {
        let event = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.started {
                return Ok(());
            }
            st.started = true;
            st.exec_start = Some(Instant::now());
            let kind = ExecutionEventKind::ExecutionStarted {
                streaming: st.streaming,
                route_count: st.route_count,
                max_attempts_per_route: st.max_attempts_per_route,
            };
            st.build_event(kind)
        };
        self.dispatch(event)
    }

    pub(crate) fn emit_route_selected(
        &self,
        route: &LlmRoute,
        selection_reason: RouteSelectionKind,
    ) -> Result<(), LlmError> {
        let event = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active_route = Some((
                route.route_id.clone(),
                route.provider_id.clone(),
                route.model.clone(),
            ));
            st.active_attempt = None;
            st.attempt_start = None;
            st.build_event(ExecutionEventKind::RouteSelected {
                route_id: route.route_id.clone(),
                provider_id: route.provider_id.clone(),
                model: route.model.clone(),
                selection_reason,
            })
        };
        self.dispatch(event)
    }

    pub(crate) fn emit_attempt_started(
        &self,
        route: &LlmRoute,
        attempt: usize,
        credential_rotated: bool,
    ) -> Result<(), LlmError> {
        let event = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.attempt_start = Some(Instant::now());
            st.active_route = Some((
                route.route_id.clone(),
                route.provider_id.clone(),
                route.model.clone(),
            ));
            st.active_attempt = Some(attempt);
            st.total_attempts = st.total_attempts.saturating_add(1);
            st.latest_usage = None;
            st.build_event(ExecutionEventKind::AttemptStarted {
                route_id: route.route_id.clone(),
                provider_id: route.provider_id.clone(),
                model: route.model.clone(),
                attempt,
                credential_rotated,
            })
        };
        self.dispatch(event)
    }

    pub(crate) fn on_stream_event(
        &self,
        event: &LlmStreamEvent,
        next_phase_label: &'static str,
    ) -> Result<(), LlmError> {
        let first_token_event = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.latest_stream_phase = Some(next_phase_label);
            if let LlmStreamEvent::Usage(usage) = event {
                st.latest_usage = Some(usage.clone());
            }
            if st.ttft_ms.is_none() && is_first_token_event(event) {
                let ttft_ms = st.exec_elapsed_ms();
                st.ttft_ms = Some(ttft_ms);
                st.active_route
                    .clone()
                    .map(|(route_id, provider_id, model)| {
                        let attempt = st.active_attempt.unwrap_or(1);
                        st.build_event(ExecutionEventKind::FirstToken {
                            route_id,
                            provider_id,
                            model,
                            attempt,
                            ttft_ms,
                        })
                    })
            } else {
                None
            }
        };
        if let Some(ev) = first_token_event {
            self.dispatch(ev)?;
        }
        Ok(())
    }

    pub(crate) fn emit_attempt_failed(
        &self,
        route: &LlmRoute,
        attempt: usize,
        error: &LlmError,
        stream_phase: Option<&'static str>,
        credential_rotated: bool,
    ) -> Result<(), LlmError> {
        let event = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(phase) = stream_phase {
                st.latest_stream_phase = Some(phase);
            }
            let latency_ms = st.attempt_elapsed_ms();
            st.active_attempt = None;
            st.attempt_start = None;
            let failure_kind = error_failure_kind(error);
            let (status, retry_after_ms, diagnostic_code) = match error.as_provider() {
                Some(provider) => (
                    provider.status,
                    error.retry_after_ms(),
                    diagnostic_code_from_excerpt(provider.body_excerpt.as_deref()),
                ),
                None => (None, None, None),
            };
            st.build_event(ExecutionEventKind::AttemptFailed {
                route_id: route.route_id.clone(),
                provider_id: route.provider_id.clone(),
                model: route.model.clone(),
                attempt,
                latency_ms,
                failure_kind,
                status,
                retry_after_ms,
                diagnostic_code,
                stream_phase: stream_phase.map(str::to_string),
                credential_rotated,
            })
        };
        self.dispatch(event)
    }

    pub(crate) fn emit_credential_cooled(
        &self,
        route: &LlmRoute,
        cooldown_ms: u64,
        failure_kind: LlmFailureKind,
    ) -> Result<(), LlmError> {
        let event = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.build_event(ExecutionEventKind::CredentialCooled {
                route_id: route.route_id.clone(),
                provider_id: route.provider_id.clone(),
                cooldown_ms,
                failure_kind,
            })
        };
        self.dispatch(event)
    }

    pub(crate) fn emit_admission_rejected(&self) -> Result<(), LlmError> {
        let (rejected_ev, completed_ev) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.completed {
                return Ok(());
            }
            st.completed = true;
            let max_concurrent_requests = st.config.max_concurrent_requests.unwrap_or(0);
            let total_latency_ms = st.exec_elapsed_ms();
            let ev1 = st.build_event(ExecutionEventKind::AdmissionRejected {
                max_concurrent_requests,
            });
            let kind2 = ExecutionEventKind::ExecutionCompleted {
                outcome: ExecutionOutcome::AdmissionRejected,
                total_latency_ms,
                ttft_ms: None,
                total_attempts: st.total_attempts,
                final_route_id: None,
                final_provider_id: None,
                final_model: None,
                finish_reason: None,
                usage: None,
                advisory_cost: None,
                failure_kind: Some(LlmFailureKind::ProviderOverloaded),
            };
            let ev2 = st.build_event(kind2);
            (ev1, ev2)
        };
        self.dispatch(rejected_ev)?;
        self.dispatch(completed_ev)
    }

    pub(crate) fn emit_cancelled(&self, reason: Option<String>) -> Result<(), LlmError> {
        let (cancel_ev, completed_ev) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.completed {
                return Ok(());
            }
            st.completed = true;
            let attempt_latency_ms = st.attempt_elapsed_ms();
            let total_latency_ms = st.exec_elapsed_ms();
            let (route_id, provider_id, model) = match &st.active_route {
                Some((r, p, m)) => (Some(r.clone()), Some(p.clone()), Some(m.clone())),
                None => (None, None, None),
            };
            let kind1 = ExecutionEventKind::AttemptCancelled {
                route_id: route_id.clone(),
                provider_id: provider_id.clone(),
                model: model.clone(),
                attempt: st.active_attempt,
                latency_ms: attempt_latency_ms,
                reason,
            };
            let ev1 = st.build_event(kind1);
            let kind2 = ExecutionEventKind::ExecutionCompleted {
                outcome: ExecutionOutcome::Cancelled,
                total_latency_ms,
                ttft_ms: st.ttft_ms,
                total_attempts: st.total_attempts,
                final_route_id: route_id,
                final_provider_id: provider_id,
                final_model: model,
                finish_reason: None,
                usage: st.latest_usage.clone(),
                advisory_cost: None,
                failure_kind: Some(LlmFailureKind::NonRetryable),
            };
            let ev2 = st.build_event(kind2);
            (ev1, ev2)
        };
        self.dispatch(cancel_ev)?;
        self.dispatch(completed_ev)
    }

    pub(crate) fn emit_deadline_exceeded(&self, timeout_ms: u64) -> Result<(), LlmError> {
        let (deadline_ev, completed_ev) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.completed {
                return Ok(());
            }
            st.completed = true;
            let elapsed_ms = st.exec_elapsed_ms();
            let (final_route_id, final_provider_id, final_model) = match &st.active_route {
                Some((r, p, m)) => (Some(r.clone()), Some(p.clone()), Some(m.clone())),
                None => (None, None, None),
            };
            let kind1 = ExecutionEventKind::DeadlineExceeded {
                timeout_ms,
                elapsed_ms,
                stream_phase: st.latest_stream_phase.map(str::to_string),
            };
            let ev1 = st.build_event(kind1);
            let kind2 = ExecutionEventKind::ExecutionCompleted {
                outcome: ExecutionOutcome::DeadlineExceeded,
                total_latency_ms: elapsed_ms,
                ttft_ms: st.ttft_ms,
                total_attempts: st.total_attempts,
                final_route_id,
                final_provider_id,
                final_model,
                finish_reason: None,
                usage: st.latest_usage.clone(),
                advisory_cost: None,
                failure_kind: Some(LlmFailureKind::NonRetryable),
            };
            let ev2 = st.build_event(kind2);
            (ev1, ev2)
        };
        self.dispatch(deadline_ev)?;
        self.dispatch(completed_ev)
    }

    pub(crate) fn emit_attempt_and_execution_succeeded(
        &self,
        finish_reason: Option<LlmFinishReason>,
        explicit_usage: Option<LlmUsage>,
    ) -> Result<(), LlmError> {
        let (attempt_ev, completed_ev) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.completed {
                return Ok(());
            }
            st.completed = true;
            let usage = explicit_usage.or_else(|| st.latest_usage.clone());
            let (route_id, provider_id, model) = st
                .active_route
                .clone()
                .unwrap_or_else(|| (String::new(), String::new(), String::new()));
            let attempt = st.active_attempt.unwrap_or(1);
            let attempt_latency_ms = st.attempt_elapsed_ms();
            let total_latency_ms = st.exec_elapsed_ms();
            let advisory_cost = st.estimate_cost(&provider_id, &model, usage.as_ref());

            let ev1 = st.build_event(ExecutionEventKind::AttemptCompleted {
                route_id: route_id.clone(),
                provider_id: provider_id.clone(),
                model: model.clone(),
                attempt,
                latency_ms: attempt_latency_ms,
                finish_reason: finish_reason.clone(),
                usage: usage.clone(),
                advisory_cost: advisory_cost.clone(),
            });
            let kind2 = ExecutionEventKind::ExecutionCompleted {
                outcome: ExecutionOutcome::Succeeded,
                total_latency_ms,
                ttft_ms: st.ttft_ms,
                total_attempts: st.total_attempts,
                final_route_id: (!route_id.is_empty()).then_some(route_id),
                final_provider_id: (!provider_id.is_empty()).then_some(provider_id),
                final_model: (!model.is_empty()).then_some(model),
                finish_reason,
                usage,
                advisory_cost,
                failure_kind: None,
            };
            let ev2 = st.build_event(kind2);
            (ev1, ev2)
        };
        self.dispatch(attempt_ev)?;
        self.dispatch(completed_ev)
    }

    pub(crate) fn emit_execution_failed(&self, error: &LlmError) -> Result<(), LlmError> {
        let completed_ev = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.completed {
                return Ok(());
            }
            st.completed = true;
            let total_latency_ms = st.exec_elapsed_ms();
            let (final_route_id, final_provider_id, final_model) = match &st.active_route {
                Some((r, p, m)) => (Some(r.clone()), Some(p.clone()), Some(m.clone())),
                None => (None, None, None),
            };
            let kind = ExecutionEventKind::ExecutionCompleted {
                outcome: ExecutionOutcome::Failed,
                total_latency_ms,
                ttft_ms: st.ttft_ms,
                total_attempts: st.total_attempts,
                final_route_id,
                final_provider_id,
                final_model,
                finish_reason: None,
                usage: st.latest_usage.clone(),
                advisory_cost: None,
                failure_kind: Some(error_failure_kind(error)),
            };
            st.build_event(kind)
        };
        self.dispatch(completed_ev)
    }

    /// Best-effort terminal emission when an in-flight future or stream is dropped before completion.
    pub(crate) fn emit_cancelled_on_drop(&self, reason: &'static str) {
        let pair = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !st.started || st.completed {
                return;
            }
            st.completed = true;
            let attempt_latency_ms = st.attempt_elapsed_ms();
            let total_latency_ms = st.exec_elapsed_ms();
            let (route_id, provider_id, model) = match &st.active_route {
                Some((r, p, m)) => (Some(r.clone()), Some(p.clone()), Some(m.clone())),
                None => (None, None, None),
            };
            let kind1 = ExecutionEventKind::AttemptCancelled {
                route_id: route_id.clone(),
                provider_id: provider_id.clone(),
                model: model.clone(),
                attempt: st.active_attempt,
                latency_ms: attempt_latency_ms,
                reason: Some(reason.to_string()),
            };
            let ev1 = st.build_event(kind1);
            let kind2 = ExecutionEventKind::ExecutionCompleted {
                outcome: ExecutionOutcome::Cancelled,
                total_latency_ms,
                ttft_ms: st.ttft_ms,
                total_attempts: st.total_attempts,
                final_route_id: route_id,
                final_provider_id: provider_id,
                final_model: model,
                finish_reason: None,
                usage: st.latest_usage.clone(),
                advisory_cost: None,
                failure_kind: Some(LlmFailureKind::NonRetryable),
            };
            let ev2 = st.build_event(kind2);
            (st.config.sink.clone(), ev1, ev2)
        };
        let (sink, ev1, ev2) = pair;
        let _ = emit_with_mode(sink.as_ref(), ObserverMode::BestEffort, ev1);
        let _ = emit_with_mode(sink.as_ref(), ObserverMode::BestEffort, ev2);
    }

    fn dispatch(&self, event: ExecutionEvent) -> Result<(), LlmError> {
        let (sink, mode) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (st.config.sink.clone(), st.config.mode)
        };
        if let Err(audit_err) = emit_with_mode(sink.as_ref(), mode, event) {
            // Prevent drop guards or outer error handlers from emitting duplicate terminal events.
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .completed = true;
            return Err(audit_err);
        }
        Ok(())
    }
}

impl ExecObserverState {
    fn exec_elapsed_ms(&self) -> u64 {
        self.exec_start
            .map(|start| u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0)
    }

    fn attempt_elapsed_ms(&self) -> u64 {
        self.attempt_start
            .map(|start| u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX))
            .unwrap_or_else(|| self.exec_elapsed_ms())
    }

    fn estimate_cost(
        &self,
        provider_id: &str,
        model: &str,
        usage: Option<&LlmUsage>,
    ) -> Option<AdvisoryCostSummary> {
        let estimator = self.config.cost_estimator.as_ref()?;
        let usage = usage?;
        estimator.estimate(provider_id, model, usage)
    }

    fn build_event(&mut self, kind: ExecutionEventKind) -> ExecutionEvent {
        self.sequence = self.sequence.saturating_add(1);
        let mut event = ExecutionEvent::new(
            self.sequence,
            current_unix_ms(),
            self.execution_id.clone(),
            kind,
        );
        event.parent_execution_id = self.parent_execution_id.clone();
        event.request_id = self.request_id.clone();
        event.policy = self.config.policy_metadata.clone();
        event.tags = self.tags.clone();
        event
    }
}

/// RAII guard for `complete()` futures: ensures an in-flight future dropped externally
/// (e.g. via `tokio::select!`) emits `AttemptCancelled` + `ExecutionCompleted { Cancelled }`.
pub(crate) struct CompleteObservationGuard {
    observer: Option<ExecObserver>,
}

impl CompleteObservationGuard {
    pub(crate) fn new(observer: Option<ExecObserver>) -> Self {
        Self { observer }
    }
}

impl Drop for CompleteObservationGuard {
    fn drop(&mut self) {
        if let Some(observer) = &self.observer {
            observer.emit_cancelled_on_drop("complete future dropped before completion");
        }
    }
}

/// Outermost stream wrapper providing exact `1 ExecutionStarted : 1 ExecutionCompleted`
/// guarantees across success, failure, admission rejection, deadline timeout, and early drop.
///
/// Field declaration order guarantees `inner` (DeadlineStream -> AdmissionStream -> StreamRun ->
/// HalfOpenProbeGuard -> OwnedSemaphorePermit) is dropped BEFORE `observer` runs its `Drop` hook.
pub(crate) struct ObservedStream {
    inner: Option<EventStream>,
    observer: ExecObserver,
    pre_cancel_reason: Option<String>,
    done: bool,
}

impl ObservedStream {
    pub(crate) fn wrap(inner: EventStream, observer: ExecObserver) -> EventStream {
        Box::pin(Self {
            inner: Some(inner),
            observer,
            pre_cancel_reason: None,
            done: false,
        })
    }

    pub(crate) fn wrap_pre_cancelled(
        inner: EventStream,
        observer: ExecObserver,
        reason: Option<String>,
    ) -> EventStream {
        Box::pin(Self {
            inner: Some(inner),
            observer,
            pre_cancel_reason: reason,
            done: false,
        })
    }

    fn finish_with(
        &mut self,
        item: Option<Result<LlmStreamEvent, LlmError>>,
    ) -> Poll<Option<Result<LlmStreamEvent, LlmError>>> {
        self.done = true;
        self.inner = None;
        Poll::Ready(item)
    }
}

impl Drop for ObservedStream {
    fn drop(&mut self) {
        // Release inner stream (permits, half-open probe, sockets) first.
        self.inner = None;
        self.observer
            .emit_cancelled_on_drop("stream dropped before completion");
    }
}

impl Stream for ObservedStream {
    type Item = Result<LlmStreamEvent, LlmError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let state = self.get_mut();
        if state.done {
            return Poll::Ready(None);
        }
        if !state.observer.is_started() {
            if let Err(audit_err) = state.observer.emit_started() {
                return state.finish_with(Some(Err(audit_err)));
            }
        }
        let result = state
            .inner
            .as_mut()
            .expect("observed stream inner initialized")
            .as_mut()
            .poll_next(cx);
        match result {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Ok(event))) => {
                let next_phase = crate::reliable_driver::stream_phase_after_event(&event);
                if let Err(audit_err) = state.observer.on_stream_event(&event, next_phase) {
                    return state.finish_with(Some(Err(audit_err)));
                }
                if let LlmStreamEvent::MessageEnd { ref finish_reason } = event {
                    if let Err(audit_err) = state
                        .observer
                        .emit_attempt_and_execution_succeeded(finish_reason.clone(), None)
                    {
                        return state.finish_with(Some(Err(audit_err)));
                    }
                    return state.finish_with(Some(Ok(event)));
                }
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(Some(Err(error))) => {
                // Release permits / probe before emitting terminal audit event.
                state.inner = None;
                state.done = true;
                if !state.observer.is_completed() {
                    let emit_res = match &error {
                        LlmError::DeadlineExceeded { timeout_ms } => {
                            state.observer.emit_deadline_exceeded(*timeout_ms)
                        }
                        LlmError::Cancelled { message } => {
                            let reason = state
                                .pre_cancel_reason
                                .take()
                                .or_else(|| Some(message.clone()));
                            state.observer.emit_cancelled(reason)
                        }
                        _ if state.observer.has_admission_limit()
                            && state.observer.total_attempts() == 0
                            && is_admission_rejected_error(&error) =>
                        {
                            state.observer.emit_admission_rejected()
                        }
                        _ => state.observer.emit_execution_failed(&error),
                    };
                    if let Err(audit_err) = emit_res {
                        return Poll::Ready(Some(Err(audit_err)));
                    }
                }
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                state.inner = None;
                state.done = true;
                if !state.observer.is_completed() {
                    let eof_err = LlmError::provider(
                        LlmFailureKind::Transient,
                        None,
                        None,
                        None,
                        Some("provider stream ended without terminal event".into()),
                        None,
                    );
                    if let Err(audit_err) = state.observer.emit_execution_failed(&eof_err) {
                        return Poll::Ready(Some(Err(audit_err)));
                    }
                }
                Poll::Ready(None)
            }
        }
    }
}

fn is_first_token_event(event: &LlmStreamEvent) -> bool {
    match event {
        LlmStreamEvent::TextDelta(text) | LlmStreamEvent::ThinkingDelta(text) => !text.is_empty(),
        LlmStreamEvent::ToolCallStart { .. } | LlmStreamEvent::MessageEnd { .. } => true,
        LlmStreamEvent::MessageStart
        | LlmStreamEvent::ToolCallArgumentsDelta { .. }
        | LlmStreamEvent::ToolCallEnd { .. }
        | LlmStreamEvent::Usage(_) => false,
    }
}

fn is_admission_rejected_error(error: &LlmError) -> bool {
    error.as_provider().is_some_and(|provider| {
        provider.kind == LlmFailureKind::ProviderOverloaded
            && provider.provider_id.is_none()
            && provider.model.is_none()
            && provider.status.is_none()
            && provider.body_excerpt.as_deref() == Some("concurrency_limit_reached")
    })
}

fn error_failure_kind(error: &LlmError) -> LlmFailureKind {
    match error {
        LlmError::Provider(provider) => provider.kind.clone(),
        LlmError::Unsupported { .. } => LlmFailureKind::UnsupportedFeature,
        LlmError::Cancelled { .. } | LlmError::DeadlineExceeded { .. } => {
            LlmFailureKind::NonRetryable
        }
    }
}
