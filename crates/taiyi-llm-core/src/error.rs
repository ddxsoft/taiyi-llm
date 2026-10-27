use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmFailureKind {
    AuthMissing,
    AuthRejected,
    RateLimited { retry_after_ms: Option<u64> },
    ContextOverflow,
    Transient,
    ProviderOverloaded,
    QuotaExceeded,
    SchemaMismatch,
    InvalidRequest,
    UnsupportedFeature,
    NonRetryable,
}

impl LlmFailureKind {
    pub fn is_credential_rotatable(&self) -> bool {
        matches!(self, Self::AuthRejected | Self::RateLimited { .. })
    }

    pub fn is_retryable_within_route(&self) -> bool {
        matches!(
            self,
            Self::Transient | Self::ProviderOverloaded | Self::RateLimited { .. }
        )
    }

    pub fn should_skip_to_next_route(&self) -> bool {
        matches!(
            self,
            Self::AuthMissing
                | Self::AuthRejected
                | Self::RateLimited { .. }
                | Self::ContextOverflow
                | Self::QuotaExceeded
                | Self::SchemaMismatch
                | Self::NonRetryable
        )
    }
}

#[derive(Debug, thiserror::Error, Serialize, Deserialize)]
pub enum LlmError {
    #[error("llm call failed: kind={kind:?}, provider={provider_id:?}, model={model:?}, status={status:?}")]
    Provider {
        kind: LlmFailureKind,
        provider_id: Option<String>,
        model: Option<String>,
        status: Option<u16>,
        body_excerpt: Option<String>,
        retry_after_ms: Option<u64>,
        #[source]
        #[serde(skip)]
        source: Option<Box<dyn std::error::Error + Send + Sync + 'static>>,
    },

    #[error("llm feature is unsupported: {message}")]
    Unsupported { message: String },

    #[error("llm request was cancelled: {message}")]
    Cancelled { message: String },

    #[error("llm request deadline exceeded after {timeout_ms}ms")]
    DeadlineExceeded { timeout_ms: u64 },
}

impl LlmError {
    pub fn deadline_exceeded(timeout_ms: u64) -> Self {
        Self::DeadlineExceeded { timeout_ms }
    }

    pub fn provider(
        kind: LlmFailureKind,
        provider_id: Option<String>,
        model: Option<String>,
        status: Option<u16>,
        body_excerpt: Option<String>,
        retry_after_ms: Option<u64>,
    ) -> Self {
        Self::Provider {
            kind,
            provider_id,
            model,
            status,
            body_excerpt,
            retry_after_ms,
            source: None,
        }
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported {
            message: message.into(),
        }
    }

    pub fn cancelled(message: impl Into<String>) -> Self {
        Self::Cancelled {
            message: message.into(),
        }
    }
}
