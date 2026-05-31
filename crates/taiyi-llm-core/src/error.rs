#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmFailureKind {
    UnsupportedFeature,
}

#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("llm feature is unsupported: {message}")]
    Unsupported { message: String },
}
