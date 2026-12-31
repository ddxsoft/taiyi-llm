use std::{
    collections::hash_map::RandomState,
    hash::{BuildHasher, Hasher},
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
};

use taiyi_llm_core::{LlmError, LlmFailureKind};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackRevertPolicy {
    ManualOnly,
    AfterTtlMs(u64),
}

/// Retry backoff strategy within a route. Defaults to [`BackoffStrategy::Linear`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum BackoffStrategy {
    /// Linear backoff: `min(base_backoff_ms * attempt, max_backoff_ms)`.
    #[default]
    Linear,
    /// Exponential backoff with bounded jitter:
    /// `raw = min(base_ms * 2^(attempt - 1), max_ms)`.
    /// `base_ms` and `max_ms` must be in `1..=u32::MAX` milliseconds with `max_ms >= base_ms`.
    /// `jitter_ratio_bps` is in `0..=10_000` (e.g. `5_000` = equal jitter `[50%, 100%]`,
    /// `10_000` = full jitter `[0%, 100%]`, `0` = deterministic exponential).
    ExponentialWithJitter {
        base_ms: u64,
        max_ms: u64,
        jitter_ratio_bps: u16,
    },
}

impl BackoffStrategy {
    pub(crate) fn validate(&self) -> Result<(), LlmError> {
        if let Self::ExponentialWithJitter {
            base_ms,
            max_ms,
            jitter_ratio_bps,
        } = self
        {
            let valid_ms = 1..=u64::from(u32::MAX);
            if !valid_ms.contains(base_ms) {
                return Err(LlmError::unsupported(
                    "exponential backoff base_ms must be in 1..=4294967295",
                ));
            }
            if !valid_ms.contains(max_ms) || *max_ms < *base_ms {
                return Err(LlmError::unsupported(
                    "exponential backoff max_ms must be in base_ms..=4294967295",
                ));
            }
            if *jitter_ratio_bps > 10_000 {
                return Err(LlmError::unsupported(
                    "exponential backoff jitter_ratio_bps must be in 0..=10000",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn max_backoff_ms(&self, policy: &LlmFallbackPolicy) -> u64 {
        match self {
            Self::Linear => policy.max_backoff_ms,
            Self::ExponentialWithJitter { max_ms, .. } => *max_ms,
        }
    }

    pub(crate) fn compute_delay_ms(
        &self,
        policy: &LlmFallbackPolicy,
        attempt: usize,
        hint: Option<u64>,
        jitter_unit: u64,
    ) -> Option<u64> {
        let effective_max = self.max_backoff_ms(policy);
        if hint.is_some_and(|ms| ms > effective_max) {
            return None;
        }
        let local = match self {
            Self::Linear => policy
                .base_backoff_ms
                .saturating_mul(attempt as u64)
                .min(policy.max_backoff_ms),
            Self::ExponentialWithJitter {
                base_ms,
                max_ms,
                jitter_ratio_bps,
            } => {
                let shift = attempt.saturating_sub(1).min(63) as u32;
                let multiplier = 1u64.checked_shl(shift).unwrap_or(u64::MAX);
                let raw = base_ms.saturating_mul(multiplier).min(*max_ms);
                if *jitter_ratio_bps == 0 {
                    raw
                } else {
                    let keep_bps = u128::from(10_000u16.saturating_sub(*jitter_ratio_bps));
                    let floor = ((u128::from(raw) * keep_bps) / 10_000) as u64;
                    let span = raw.saturating_sub(floor);
                    if span == 0 {
                        raw
                    } else {
                        let offset = jitter_unit % span.saturating_add(1);
                        floor.saturating_add(offset)
                    }
                }
            }
        };
        Some(local.max(hint.unwrap_or(0)))
    }
}

/// Per-process randomly seeded lock-free splitmix64 PRNG for retry jitter without external RNG crates.
pub(crate) fn next_jitter_u64() -> u64 {
    static STATE: OnceLock<AtomicU64> = OnceLock::new();
    let state = STATE.get_or_init(|| {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        let seed = hasher.finish() ^ 0x9e37_79b9_7f4a_7c15;
        AtomicU64::new(seed)
    });
    let mut z = state
        .fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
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
