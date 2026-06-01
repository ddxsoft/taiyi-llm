use taiyi_llm_core::LlmFailureKind;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackRevertPolicy {
    ManualOnly,
    AfterTtlMs(u64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmFallbackPolicy {
    pub max_attempts_per_route: usize,
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub suppress_ttl_ms: u64,
    pub fallback_on_invalid_request: bool,
    pub revert_policy: FallbackRevertPolicy,
}

impl Default for LlmFallbackPolicy {
    fn default() -> Self {
        Self {
            max_attempts_per_route: 2,
            base_backoff_ms: 10,
            max_backoff_ms: 100,
            suppress_ttl_ms: 30_000,
            fallback_on_invalid_request: false,
            revert_policy: FallbackRevertPolicy::ManualOnly,
        }
    }
}

impl LlmFallbackPolicy {
    pub fn should_retry_within_route(&self, kind: &LlmFailureKind) -> bool {
        matches!(
            kind,
            LlmFailureKind::Transient
                | LlmFailureKind::ProviderOverloaded
                | LlmFailureKind::RateLimited { .. }
        )
    }

    pub fn should_fallback(&self, kind: &LlmFailureKind) -> bool {
        match kind {
            LlmFailureKind::InvalidRequest => self.fallback_on_invalid_request,
            LlmFailureKind::UnsupportedFeature => self.fallback_on_invalid_request,
            LlmFailureKind::Transient
            | LlmFailureKind::ProviderOverloaded
            | LlmFailureKind::AuthMissing
            | LlmFailureKind::AuthRejected
            | LlmFailureKind::RateLimited { .. }
            | LlmFailureKind::ContextOverflow
            | LlmFailureKind::QuotaExceeded
            | LlmFailureKind::SchemaMismatch
            | LlmFailureKind::NonRetryable => true,
        }
    }
}
