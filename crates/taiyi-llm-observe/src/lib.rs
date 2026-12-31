//! Provider-neutral execution observability contracts and non-blocking sinks
//! for the Taiyi shared LLM provider runtime.

pub mod error;
pub mod event;
pub mod sanitize;
pub mod sink;
#[cfg(feature = "tracing")]
pub mod tracing_sink;

pub use error::ObserveError;
pub use event::{
    current_unix_ms, generate_execution_id, AdvisoryCostEstimator, AdvisoryCostSummary,
    ExecutionEvent, ExecutionEventKind, ExecutionOutcome, ExecutionPolicyMetadata, ObserverMode,
    RouteSelectionKind, EXECUTION_EVENT_SCHEMA_VERSION,
};
pub use sanitize::{
    redact_secrets_text, sanitize_diagnostic_code, sanitize_event, MAX_CURRENCY_CHARS,
    MAX_DIAGNOSTIC_CODE_CHARS, MAX_EVENT_TAGS, MAX_ID_CHARS, MAX_POLICY_FIELD_CHARS,
    MAX_REASON_CHARS, MAX_ROUTE_FIELD_CHARS, MAX_TAG_KEY_CHARS, MAX_TAG_VALUE_CHARS,
};
pub use sink::{
    decode_events_jsonl, emit_with_mode, encode_events_jsonl, BoundedChannelEventSink,
    ExecutionEventSink, FanoutExecutionEventSink, NoopExecutionEventSink,
    RecordingExecutionEventSink, DEFAULT_RECORDING_CAPACITY, MAX_CHANNEL_CAPACITY, MAX_JSONL_BYTES,
    MAX_JSONL_EVENTS,
};
#[cfg(feature = "tracing")]
pub use tracing_sink::TracingExecutionEventSink;
