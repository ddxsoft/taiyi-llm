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

#[derive(Debug, Serialize, Deserialize)]
pub struct LlmProviderError {
    pub kind: LlmFailureKind,
    pub provider_id: Option<String>,
    pub model: Option<String>,
    pub status: Option<u16>,
    pub body_excerpt: Option<String>,
    pub retry_after_ms: Option<u64>,
    #[serde(skip)]
    pub source: Option<Box<dyn std::error::Error + Send + Sync + 'static>>,
}

impl std::fmt::Display for LlmProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "kind={:?}, provider={:?}, model={:?}, status={:?}",
            self.kind, self.provider_id, self.model, self.status
        )
    }
}

impl std::error::Error for LlmProviderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|err| err as &(dyn std::error::Error + 'static))
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub enum LlmError {
    Provider(Box<LlmProviderError>),
    Unsupported { message: String },
    Cancelled { message: String },
    DeadlineExceeded { timeout_ms: u64 },
}

impl std::fmt::Display for LlmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Provider(err) => write!(f, "llm call failed: {err}"),
            Self::Unsupported { message } => write!(f, "llm feature is unsupported: {message}"),
            Self::Cancelled { message } => write!(f, "llm request was cancelled: {message}"),
            Self::DeadlineExceeded { timeout_ms } => {
                write!(f, "llm request deadline exceeded after {timeout_ms}ms")
            }
        }
    }
}

impl std::error::Error for LlmError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Provider(err) => err.source(),
            Self::Unsupported { .. } | Self::Cancelled { .. } | Self::DeadlineExceeded { .. } => {
                None
            }
        }
    }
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
        Self::Provider(Box::new(LlmProviderError {
            kind,
            provider_id,
            model,
            status,
            body_excerpt,
            retry_after_ms,
            source: None,
        }))
    }

    pub fn provider_with_source(
        kind: LlmFailureKind,
        provider_id: Option<String>,
        model: Option<String>,
        status: Option<u16>,
        body_excerpt: Option<String>,
        retry_after_ms: Option<u64>,
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    ) -> Self {
        Self::Provider(Box::new(LlmProviderError {
            kind,
            provider_id,
            model,
            status,
            body_excerpt,
            retry_after_ms,
            source: Some(source),
        }))
    }

    pub fn as_provider(&self) -> Option<&LlmProviderError> {
        match self {
            Self::Provider(err) => Some(err),
            _ => None,
        }
    }

    pub fn failure_kind(&self) -> Option<&LlmFailureKind> {
        self.as_provider().map(|err| &err.kind)
    }

    pub fn status(&self) -> Option<u16> {
        self.as_provider().and_then(|err| err.status)
    }

    /// Returns the effective `retry_after_ms` hint, taking the maximum of
    /// `LlmProviderError::retry_after_ms` and `LlmFailureKind::RateLimited { retry_after_ms }`.
    pub fn retry_after_ms(&self) -> Option<u64> {
        let provider = self.as_provider()?;
        let nested = match &provider.kind {
            LlmFailureKind::RateLimited { retry_after_ms } => *retry_after_ms,
            _ => None,
        };
        provider.retry_after_ms.into_iter().chain(nested).max()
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
