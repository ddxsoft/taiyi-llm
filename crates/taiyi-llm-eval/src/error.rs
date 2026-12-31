use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EvalError {
    #[error("invalid evaluation dataset: {message}")]
    InvalidDataset { message: String },
    #[error("invalid evaluation run configuration: {message}")]
    InvalidConfig { message: String },
    #[error("evaluation execution failed: {message}")]
    Execution { message: String },
    #[error("evaluation codec error: {message}")]
    Codec { message: String },
    #[error(transparent)]
    Observe(#[from] taiyi_llm_observe::ObserveError),
}
