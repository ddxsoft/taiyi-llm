use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

use taiyi_llm_core::{LlmError, LlmFailureKind};
use tokio::sync::mpsc;

use crate::{
    sanitize::sanitize_free_text, sanitize_event, ExecutionEvent, ObserveError, ObserverMode,
    EXECUTION_EVENT_SCHEMA_VERSION, MAX_REASON_CHARS,
};

pub const MAX_CHANNEL_CAPACITY: usize = 65_536;
pub const DEFAULT_RECORDING_CAPACITY: usize = 4_096;
pub const MAX_JSONL_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_JSONL_EVENTS: usize = MAX_CHANNEL_CAPACITY;

/// Non-blocking sink for provider-neutral execution lifecycle events.
pub trait ExecutionEventSink: Send + Sync {
    fn emit(&self, event: ExecutionEvent) -> Result<(), ObserveError>;
}

/// Emits a sanitized event respecting [`ObserverMode`]:
/// - [`ObserverMode::BestEffort`]: sink errors never disrupt the LLM call path.
/// - [`ObserverMode::RequiredAudit`]: sink errors propagate as sanitized, bounded non-retryable [`LlmError`].
pub fn emit_with_mode(
    sink: &dyn ExecutionEventSink,
    mode: ObserverMode,
    event: ExecutionEvent,
) -> Result<(), LlmError> {
    let sanitized = sanitize_event(event);
    match (sink.emit(sanitized), mode) {
        (Ok(()), _) => Ok(()),
        (Err(_), ObserverMode::BestEffort) => Ok(()),
        (Err(err), ObserverMode::RequiredAudit) => {
            let safe_excerpt = sanitize_free_text(&err.to_string(), MAX_REASON_CHARS);
            Err(LlmError::provider(
                LlmFailureKind::NonRetryable,
                None,
                None,
                None,
                Some(safe_excerpt),
                None,
            ))
        }
    }
}

#[derive(Debug, Default)]
pub struct NoopExecutionEventSink;

impl ExecutionEventSink for NoopExecutionEventSink {
    fn emit(&self, _event: ExecutionEvent) -> Result<(), ObserveError> {
        Ok(())
    }
}

/// Non-blocking bounded channel sink backed by `tokio::sync::mpsc`.
///
/// Uses `try_send` so slow consumers never block LLM calls or consume request deadlines.
/// When full or closed, drops the event, increments [`Self::dropped_count`], and returns
/// [`ObserveError::SinkFull`] or [`ObserveError::SinkClosed`].
#[derive(Debug)]
pub struct BoundedChannelEventSink {
    sender: mpsc::Sender<ExecutionEvent>,
    capacity: usize,
    dropped: AtomicU64,
}

impl BoundedChannelEventSink {
    pub fn new(capacity: usize) -> Result<(Self, mpsc::Receiver<ExecutionEvent>), ObserveError> {
        if capacity == 0 || capacity > MAX_CHANNEL_CAPACITY {
            return Err(ObserveError::InvalidCapacity {
                capacity,
                max: MAX_CHANNEL_CAPACITY,
            });
        }
        let (sender, receiver) = mpsc::channel(capacity);
        Ok((
            Self {
                sender,
                capacity,
                dropped: AtomicU64::new(0),
            },
            receiver,
        ))
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Acquire)
    }
}

impl ExecutionEventSink for BoundedChannelEventSink {
    fn emit(&self, event: ExecutionEvent) -> Result<(), ObserveError> {
        let sanitized = sanitize_event(event);
        match self.sender.try_send(sanitized) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                let dropped_total = self.dropped.fetch_add(1, Ordering::AcqRel) + 1;
                Err(ObserveError::SinkFull { dropped_total })
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.dropped.fetch_add(1, Ordering::AcqRel);
                Err(ObserveError::SinkClosed)
            }
        }
    }
}

/// Bounded in-memory recorder for tests, diagnostics, and offline JSONL replay export.
#[derive(Debug)]
pub struct RecordingExecutionEventSink {
    events: Mutex<Vec<ExecutionEvent>>,
    max_events: usize,
    dropped: AtomicU64,
}

impl Default for RecordingExecutionEventSink {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_RECORDING_CAPACITY).expect("default recording capacity valid")
    }
}

impl RecordingExecutionEventSink {
    pub fn with_capacity(max_events: usize) -> Result<Self, ObserveError> {
        if max_events == 0 || max_events > MAX_CHANNEL_CAPACITY {
            return Err(ObserveError::InvalidCapacity {
                capacity: max_events,
                max: MAX_CHANNEL_CAPACITY,
            });
        }
        Ok(Self {
            events: Mutex::new(Vec::new()),
            max_events,
            dropped: AtomicU64::new(0),
        })
    }

    pub fn capacity(&self) -> usize {
        self.max_events
    }

    pub fn events(&self) -> Vec<ExecutionEvent> {
        self.events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Acquire)
    }

    pub fn clear(&self) {
        let mut guard = self
            .events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.clear();
        self.dropped.store(0, Ordering::Release);
    }

    pub fn to_jsonl(&self) -> Result<String, ObserveError> {
        let events = self.events();
        encode_events_jsonl(&events)
    }
}

impl ExecutionEventSink for RecordingExecutionEventSink {
    fn emit(&self, event: ExecutionEvent) -> Result<(), ObserveError> {
        let sanitized = sanitize_event(event);
        let mut guard = self
            .events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.len() >= self.max_events {
            let dropped_total = self.dropped.fetch_add(1, Ordering::AcqRel) + 1;
            return Err(ObserveError::SinkFull { dropped_total });
        }
        guard.push(sanitized);
        Ok(())
    }
}

/// Broadcasts each sanitized event to every configured sink without short-circuiting.
#[derive(Default)]
pub struct FanoutExecutionEventSink {
    sinks: Vec<Arc<dyn ExecutionEventSink>>,
}

impl std::fmt::Debug for FanoutExecutionEventSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FanoutExecutionEventSink")
            .field("sink_count", &self.sinks.len())
            .finish()
    }
}

impl FanoutExecutionEventSink {
    pub fn new(sinks: Vec<Arc<dyn ExecutionEventSink>>) -> Self {
        Self { sinks }
    }
}

impl ExecutionEventSink for FanoutExecutionEventSink {
    fn emit(&self, event: ExecutionEvent) -> Result<(), ObserveError> {
        let Some((last, rest)) = self.sinks.split_last() else {
            return Ok(());
        };
        let sanitized = sanitize_event(event);
        let mut first_error = None;
        for sink in rest {
            if let Err(err) = sink.emit(sanitized.clone()) {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
        if let Err(err) = last.emit(sanitized) {
            if first_error.is_none() {
                first_error = Some(err);
            }
        }
        match first_error {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Serializes execution events to newline-delimited JSON (JSONL), validating schema version
/// and sanitizing each event.
pub fn encode_events_jsonl(events: &[ExecutionEvent]) -> Result<String, ObserveError> {
    let mut output = String::new();
    for (idx, event) in events.iter().enumerate() {
        if event.schema_version != EXECUTION_EVENT_SCHEMA_VERSION {
            return Err(ObserveError::Codec {
                message: format!(
                    "unsupported execution event schema_version {} at index {idx} (expected {})",
                    event.schema_version, EXECUTION_EVENT_SCHEMA_VERSION
                ),
            });
        }
        let sanitized = sanitize_event(event.clone());
        let line = serde_json::to_string(&sanitized).map_err(|err| ObserveError::Codec {
            message: format!("failed to serialize execution event: {:?}", err.classify()),
        })?;
        output.push_str(&line);
        output.push('\n');
    }
    Ok(output)
}

/// Deserializes execution events from JSONL, enforcing input byte and event count bounds,
/// skipping empty lines, and validating schema version.
pub fn decode_events_jsonl(input: &str) -> Result<Vec<ExecutionEvent>, ObserveError> {
    if input.len() > MAX_JSONL_BYTES {
        return Err(ObserveError::Codec {
            message: format!(
                "JSONL input length {} exceeds maximum allowed {} bytes",
                input.len(),
                MAX_JSONL_BYTES
            ),
        });
    }
    let mut events = Vec::new();
    for (idx, raw_line) in input.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        if events.len() >= MAX_JSONL_EVENTS {
            return Err(ObserveError::Codec {
                message: format!(
                    "JSONL event count exceeds maximum allowed {MAX_JSONL_EVENTS} at line {line_no}"
                ),
            });
        }
        let event: ExecutionEvent =
            serde_json::from_str(trimmed).map_err(|err| ObserveError::Codec {
                message: format!(
                    "invalid JSONL event at line {line_no} column {}: {:?}",
                    err.column(),
                    err.classify()
                ),
            })?;
        if event.schema_version != EXECUTION_EVENT_SCHEMA_VERSION {
            return Err(ObserveError::Codec {
                message: format!(
                    "unsupported execution event schema_version {} at line {line_no} (expected {})",
                    event.schema_version, EXECUTION_EVENT_SCHEMA_VERSION
                ),
            });
        }
        events.push(sanitize_event(event));
    }
    Ok(events)
}
