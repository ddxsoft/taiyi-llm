use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ObserveError {
    #[error("execution event sink queue is full (dropped_total={dropped_total})")]
    SinkFull { dropped_total: u64 },
    #[error("execution event sink receiver is closed")]
    SinkClosed,
    #[error("execution event sink capacity {capacity} must be in 1..={max}")]
    InvalidCapacity { capacity: usize, max: usize },
    #[error("execution event codec error: {message}")]
    Codec { message: String },
    #[error("execution event sink error: {message}")]
    Custom { message: String },
}
