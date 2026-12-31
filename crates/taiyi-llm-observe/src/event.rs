use std::{
    collections::{hash_map::RandomState, BTreeMap},
    hash::{BuildHasher, Hasher},
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use taiyi_llm_core::{LlmFailureKind, LlmFinishReason, LlmUsage};

pub const EXECUTION_EVENT_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObserverMode {
    /// Telemetry sink failures are swallowed so observability never breaks LLM calls.
    #[default]
    BestEffort,
    /// Telemetry sink failures surface as explicit non-retryable errors.
    RequiredAudit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteSelectionKind {
    Primary,
    Fallback,
    HalfOpenProbe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionOutcome {
    Succeeded,
    Failed,
    Cancelled,
    DeadlineExceeded,
    AdmissionRejected,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionPolicyMetadata {
    pub policy_id: String,
    pub policy_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_digest: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisoryCostSummary {
    pub input_cost_microunits: u64,
    #[serde(default)]
    pub cached_input_cost_microunits: u64,
    #[serde(default)]
    pub cache_creation_input_cost_microunits: u64,
    pub output_cost_microunits: u64,
    #[serde(default)]
    pub reasoning_cost_microunits: u64,
    pub total_cost_microunits: u64,
    pub currency: String,
    pub effective_date: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_label: Option<String>,
}

/// Provider-neutral advisory cost estimation hook used by runtime observers.
pub trait AdvisoryCostEstimator: Send + Sync {
    fn estimate(
        &self,
        provider_id: &str,
        model: &str,
        usage: &LlmUsage,
    ) -> Option<AdvisoryCostSummary>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionEvent {
    pub schema_version: u16,
    pub sequence: u64,
    pub timestamp_unix_ms: u64,
    pub execution_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_execution_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<ExecutionPolicyMetadata>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tags: BTreeMap<String, String>,
    pub kind: ExecutionEventKind,
}

impl ExecutionEvent {
    pub fn new(
        sequence: u64,
        timestamp_unix_ms: u64,
        execution_id: impl Into<String>,
        kind: ExecutionEventKind,
    ) -> Self {
        Self {
            schema_version: EXECUTION_EVENT_SCHEMA_VERSION,
            sequence,
            timestamp_unix_ms,
            execution_id: execution_id.into(),
            parent_execution_id: None,
            request_id: None,
            policy: None,
            tags: BTreeMap::new(),
            kind,
        }
    }

    pub fn event_type(&self) -> &'static str {
        self.kind.event_type()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExecutionEventKind {
    ExecutionStarted {
        streaming: bool,
        route_count: usize,
        max_attempts_per_route: usize,
    },
    RouteSelected {
        route_id: String,
        provider_id: String,
        model: String,
        selection_reason: RouteSelectionKind,
    },
    AttemptStarted {
        route_id: String,
        provider_id: String,
        model: String,
        attempt: usize,
        credential_rotated: bool,
    },
    FirstToken {
        route_id: String,
        provider_id: String,
        model: String,
        attempt: usize,
        /// End-to-end elapsed time in milliseconds from `ExecutionStarted` (first stream poll)
        /// to the first visible token/tool-call/end event.
        ttft_ms: u64,
    },
    AttemptCompleted {
        route_id: String,
        provider_id: String,
        model: String,
        attempt: usize,
        latency_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        finish_reason: Option<LlmFinishReason>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<LlmUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        advisory_cost: Option<AdvisoryCostSummary>,
    },
    AttemptFailed {
        route_id: String,
        provider_id: String,
        model: String,
        attempt: usize,
        latency_ms: u64,
        failure_kind: LlmFailureKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<u16>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        retry_after_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diagnostic_code: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stream_phase: Option<String>,
        credential_rotated: bool,
    },
    AttemptCancelled {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        route_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attempt: Option<usize>,
        latency_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    CredentialCooled {
        route_id: String,
        provider_id: String,
        cooldown_ms: u64,
        failure_kind: LlmFailureKind,
    },
    AdmissionRejected {
        max_concurrent_requests: usize,
    },
    DeadlineExceeded {
        timeout_ms: u64,
        elapsed_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stream_phase: Option<String>,
    },
    ExecutionCompleted {
        outcome: ExecutionOutcome,
        total_latency_ms: u64,
        /// End-to-end elapsed time in milliseconds from `ExecutionStarted` (first stream poll)
        /// to the first visible token/tool-call/end event, if any was observed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ttft_ms: Option<u64>,
        total_attempts: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_route_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_provider_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        finish_reason: Option<LlmFinishReason>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<LlmUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        advisory_cost: Option<AdvisoryCostSummary>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        failure_kind: Option<LlmFailureKind>,
    },
}

impl ExecutionEventKind {
    pub fn event_type(&self) -> &'static str {
        match self {
            Self::ExecutionStarted { .. } => "execution_started",
            Self::RouteSelected { .. } => "route_selected",
            Self::AttemptStarted { .. } => "attempt_started",
            Self::FirstToken { .. } => "first_token",
            Self::AttemptCompleted { .. } => "attempt_completed",
            Self::AttemptFailed { .. } => "attempt_failed",
            Self::AttemptCancelled { .. } => "attempt_cancelled",
            Self::CredentialCooled { .. } => "credential_cooled",
            Self::AdmissionRejected { .. } => "admission_rejected",
            Self::DeadlineExceeded { .. } => "deadline_exceeded",
            Self::ExecutionCompleted { .. } => "execution_completed",
        }
    }
}

pub fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|dur| u64::try_from(dur.as_millis()).ok())
        .unwrap_or(0)
}

/// Generates a process-unique execution identifier without external UUID dependencies.
pub fn generate_execution_id() -> String {
    static PREFIX: OnceLock<u64> = OnceLock::new();
    static SEQ: AtomicU64 = AtomicU64::new(1);

    let prefix = *PREFIX.get_or_init(|| {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.write_u64(current_unix_ms());
        hasher.finish()
    });
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("exec-{prefix:016x}-{seq}")
}
