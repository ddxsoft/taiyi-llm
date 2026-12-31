use crate::{sanitize_event, ExecutionEvent, ExecutionEventKind, ExecutionEventSink, ObserveError};

/// Structured `tracing` sink for [`ExecutionEvent`].
///
/// Emits bounded, secret-safe fields without logging prompt/response payloads.
#[derive(Debug, Default)]
pub struct TracingExecutionEventSink;

impl ExecutionEventSink for TracingExecutionEventSink {
    fn emit(&self, event: ExecutionEvent) -> Result<(), ObserveError> {
        let event = sanitize_event(event);
        let execution_id = event.execution_id.as_str();
        let parent_execution_id = event.parent_execution_id.as_deref().unwrap_or("");
        let request_id = event.request_id.as_deref().unwrap_or("");
        let policy_id = event
            .policy
            .as_ref()
            .map(|p| p.policy_id.as_str())
            .unwrap_or("");
        let policy_version = event
            .policy
            .as_ref()
            .map(|p| p.policy_version.as_str())
            .unwrap_or("");
        let decision_digest = event
            .policy
            .as_ref()
            .and_then(|p| p.decision_digest.as_deref())
            .unwrap_or("");
        let event_type = event.event_type();

        match &event.kind {
            ExecutionEventKind::ExecutionStarted {
                streaming,
                route_count,
                max_attempts_per_route,
            } => {
                tracing::info!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    parent_execution_id,
                    request_id,
                    policy_id,
                    policy_version,
                    decision_digest,
                    streaming,
                    route_count,
                    max_attempts_per_route,
                    "llm execution started"
                );
            }
            ExecutionEventKind::RouteSelected {
                route_id,
                provider_id,
                model,
                selection_reason,
            } => {
                tracing::debug!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    route_id = route_id.as_str(),
                    provider_id = provider_id.as_str(),
                    model = model.as_str(),
                    selection_reason = ?selection_reason,
                    "llm route selected"
                );
            }
            ExecutionEventKind::AttemptStarted {
                route_id,
                provider_id,
                model,
                attempt,
                credential_rotated,
            } => {
                tracing::debug!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    route_id = route_id.as_str(),
                    provider_id = provider_id.as_str(),
                    model = model.as_str(),
                    attempt,
                    credential_rotated,
                    "llm attempt started"
                );
            }
            ExecutionEventKind::FirstToken {
                route_id,
                provider_id,
                model,
                attempt,
                ttft_ms,
            } => {
                tracing::debug!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    route_id = route_id.as_str(),
                    provider_id = provider_id.as_str(),
                    model = model.as_str(),
                    attempt,
                    ttft_ms,
                    "llm first token received"
                );
            }
            ExecutionEventKind::AttemptCompleted {
                route_id,
                provider_id,
                model,
                attempt,
                latency_ms,
                finish_reason,
                usage,
                advisory_cost,
            } => {
                tracing::info!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    route_id = route_id.as_str(),
                    provider_id = provider_id.as_str(),
                    model = model.as_str(),
                    attempt,
                    latency_ms,
                    finish_reason = ?finish_reason,
                    input_tokens = usage.as_ref().and_then(|u| u.input_tokens),
                    output_tokens = usage.as_ref().and_then(|u| u.output_tokens),
                    total_tokens = usage.as_ref().and_then(|u| u.total_tokens),
                    cached_input_tokens = usage.as_ref().and_then(|u| u.cached_input_tokens),
                    cache_creation_input_tokens = usage
                        .as_ref()
                        .and_then(|u| u.cache_creation_input_tokens),
                    reasoning_tokens = usage.as_ref().and_then(|u| u.reasoning_tokens),
                    total_cost_microunits = advisory_cost.as_ref().map(|c| c.total_cost_microunits),
                    cost_currency = advisory_cost.as_ref().map(|c| c.currency.as_str()).unwrap_or(""),
                    "llm attempt completed"
                );
            }
            ExecutionEventKind::AttemptFailed {
                route_id,
                provider_id,
                model,
                attempt,
                latency_ms,
                failure_kind,
                status,
                retry_after_ms,
                diagnostic_code,
                stream_phase,
                credential_rotated,
            } => {
                tracing::warn!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    route_id = route_id.as_str(),
                    provider_id = provider_id.as_str(),
                    model = model.as_str(),
                    attempt,
                    latency_ms,
                    failure_kind = ?failure_kind,
                    status,
                    retry_after_ms,
                    diagnostic_code = diagnostic_code.as_deref().unwrap_or(""),
                    stream_phase = stream_phase.as_deref().unwrap_or(""),
                    credential_rotated,
                    "llm attempt failed"
                );
            }
            ExecutionEventKind::AttemptCancelled {
                route_id,
                provider_id,
                model,
                attempt,
                latency_ms,
                reason,
            } => {
                tracing::warn!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    route_id = route_id.as_deref().unwrap_or(""),
                    provider_id = provider_id.as_deref().unwrap_or(""),
                    model = model.as_deref().unwrap_or(""),
                    attempt,
                    latency_ms,
                    reason = reason.as_deref().unwrap_or(""),
                    "llm attempt cancelled"
                );
            }
            ExecutionEventKind::CredentialCooled {
                route_id,
                provider_id,
                cooldown_ms,
                failure_kind,
            } => {
                tracing::warn!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    route_id = route_id.as_str(),
                    provider_id = provider_id.as_str(),
                    cooldown_ms,
                    failure_kind = ?failure_kind,
                    "llm credential cooled down"
                );
            }
            ExecutionEventKind::AdmissionRejected {
                max_concurrent_requests,
            } => {
                tracing::warn!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    request_id,
                    max_concurrent_requests,
                    "llm admission rejected"
                );
            }
            ExecutionEventKind::DeadlineExceeded {
                timeout_ms,
                elapsed_ms,
                stream_phase,
            } => {
                tracing::warn!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    request_id,
                    timeout_ms,
                    elapsed_ms,
                    stream_phase = stream_phase.as_deref().unwrap_or(""),
                    "llm deadline exceeded"
                );
            }
            ExecutionEventKind::ExecutionCompleted {
                outcome,
                total_latency_ms,
                ttft_ms,
                total_attempts,
                final_route_id,
                final_provider_id,
                final_model,
                finish_reason,
                usage,
                advisory_cost,
                failure_kind,
            } => {
                tracing::info!(
                    target: "taiyi_llm.observe",
                    event_type,
                    sequence = event.sequence,
                    execution_id,
                    parent_execution_id,
                    request_id,
                    policy_id,
                    policy_version,
                    decision_digest,
                    outcome = ?outcome,
                    total_latency_ms,
                    ttft_ms,
                    total_attempts,
                    final_route_id = final_route_id.as_deref().unwrap_or(""),
                    final_provider_id = final_provider_id.as_deref().unwrap_or(""),
                    final_model = final_model.as_deref().unwrap_or(""),
                    finish_reason = ?finish_reason,
                    input_tokens = usage.as_ref().and_then(|u| u.input_tokens),
                    output_tokens = usage.as_ref().and_then(|u| u.output_tokens),
                    total_tokens = usage.as_ref().and_then(|u| u.total_tokens),
                    cached_input_tokens = usage.as_ref().and_then(|u| u.cached_input_tokens),
                    cache_creation_input_tokens = usage
                        .as_ref()
                        .and_then(|u| u.cache_creation_input_tokens),
                    reasoning_tokens = usage.as_ref().and_then(|u| u.reasoning_tokens),
                    total_cost_microunits = advisory_cost.as_ref().map(|c| c.total_cost_microunits),
                    cost_currency = advisory_cost.as_ref().map(|c| c.currency.as_str()).unwrap_or(""),
                    failure_kind = ?failure_kind,
                    "llm execution completed"
                );
            }
        }
        Ok(())
    }
}
