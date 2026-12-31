use crate::{CredentialPool, CredentialRef, LlmRoute};
use std::sync::Mutex;
use taiyi_llm_core::{LlmError, LlmFailureKind};
use tokio::time::Instant;

/// Driver-local cooldown, enabled only through the reliable builder.
/// Configured durations must be 1..=u32::MAX milliseconds; longer provider
/// Retry-After hints are preserved for rate limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialCooldownPolicy {
    /// Minimum rate-limit cooldown (default: 30 seconds).
    pub rate_limit_cooldown_ms: u64,
    /// Authentication rejection cooldown (default: 60 seconds).
    pub auth_rejected_cooldown_ms: u64,
}
impl Default for CredentialCooldownPolicy {
    fn default() -> Self {
        Self {
            rate_limit_cooldown_ms: 30_000,
            auth_rejected_cooldown_ms: 60_000,
        }
    }
}
impl CredentialCooldownPolicy {
    pub(crate) fn validate(&self) -> Result<(), LlmError> {
        let valid = 1..=u64::from(u32::MAX);
        if !valid.contains(&self.rate_limit_cooldown_ms)
            || !valid.contains(&self.auth_rejected_cooldown_ms)
        {
            return Err(LlmError::unsupported(
                "credential cooldown must be 1..=4294967295 ms",
            ));
        }
        Ok(())
    }
    fn duration_ms(&self, error: &LlmError) -> Option<u64> {
        let LlmError::Provider(provider) = error else {
            return None;
        };
        match &provider.kind {
            LlmFailureKind::AuthRejected => Some(self.auth_rejected_cooldown_ms),
            LlmFailureKind::RateLimited { .. } => Some(
                self.rate_limit_cooldown_ms
                    .max(crate::reliable_driver::retry_after_hint_ms(error).unwrap_or(0)),
            ),
            _ => None,
        }
    }
}
#[derive(Debug)]
struct CooldownEntry {
    observed_at: Instant,
    duration_ms: u64,
}
impl CooldownEntry {
    fn remaining_ms(&self, now: Instant) -> u64 {
        let elapsed = now
            .saturating_duration_since(self.observed_at)
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        self.duration_ms.saturating_sub(elapsed)
    }
}
#[derive(Debug)]
pub(crate) enum CooldownSelection {
    Ready(CredentialRef),
    Unavailable { retry_after_ms: Option<u64> },
}
#[derive(Debug)]
pub(crate) struct CredentialCooldownState {
    policy: CredentialCooldownPolicy,
    entries: Mutex<Vec<Vec<Option<CooldownEntry>>>>,
}

impl CredentialCooldownState {
    pub(crate) fn new(policy: CredentialCooldownPolicy, routes: &[LlmRoute]) -> Self {
        let entries = routes
            .iter()
            .map(|route| {
                let len = route
                    .credential_pool
                    .as_ref()
                    .map_or(0, CredentialPool::len);
                (0..len).map(|_| None).collect()
            })
            .collect();
        Self {
            policy,
            entries: Mutex::new(entries),
        }
    }
    fn remaining(row: &mut [Option<CooldownEntry>], slot: usize, now: Instant) -> u64 {
        let left = row[slot]
            .as_ref()
            .map_or(0, |entry| entry.remaining_ms(now));
        if left == 0 {
            row[slot] = None;
        }
        left
    }
    pub(crate) fn select(
        &self,
        route: usize,
        pool: &CredentialPool,
        exclude: Option<&CredentialRef>,
    ) -> CooldownSelection {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let row = &mut entries[route];
        let now = Instant::now();
        let mut earliest: Option<u64> = None;
        let selected = pool.select_ref(|candidate| {
            if exclude == Some(candidate) {
                return false;
            }
            let slot = pool
                .index_of(candidate)
                .expect("candidate belongs to fixed pool");
            let left = Self::remaining(row, slot, now);
            if left == 0 {
                return true;
            }
            earliest = Some(earliest.map_or(left, |old| old.min(left)));
            false
        });
        match selected {
            Some(reference) => CooldownSelection::Ready(reference),
            None => CooldownSelection::Unavailable {
                retry_after_ms: earliest,
            },
        }
    }
    pub(crate) fn is_cooling(
        &self,
        route: usize,
        pool: &CredentialPool,
        reference: &CredentialRef,
    ) -> bool {
        let Some(slot) = pool.index_of(reference) else {
            return false;
        };
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        Self::remaining(&mut entries[route], slot, Instant::now()) > 0
    }
    #[cfg(test)]
    pub(crate) fn record_failure(
        &self,
        route: usize,
        pool: &CredentialPool,
        reference: &CredentialRef,
        error: &LlmError,
    ) -> bool {
        self.record_failure_ms(route, pool, reference, error)
            .is_some()
    }

    pub(crate) fn record_failure_ms(
        &self,
        route: usize,
        pool: &CredentialPool,
        reference: &CredentialRef,
        error: &LlmError,
    ) -> Option<u64> {
        if matches!(reference, CredentialRef::None) {
            return None;
        }
        let duration_ms = self.policy.duration_ms(error)?;
        let slot = pool.index_of(reference)?;
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        // Sample after locking so delayed writers cannot move time backwards.
        let now = Instant::now();
        let row = &mut entries[route];
        let old = Self::remaining(row, slot, now);
        let effective_ms = duration_ms.max(old);
        row[slot] = Some(CooldownEntry {
            observed_at: now,
            duration_ms: effective_ms,
        });
        Some(effective_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CredentialPool, CredentialRef, LlmRoute, ReliableLlmDriverBuilder};
    use std::time::Duration;
    use taiyi_llm_core::{LlmError, LlmFailureKind};

    fn pool() -> CredentialPool {
        CredentialPool::new(vec![
            CredentialRef::Env { name: "A".into() },
            CredentialRef::Env { name: "A".into() },
            CredentialRef::Env { name: "B".into() },
        ])
    }
    fn rate(ms: Option<u64>) -> LlmError {
        LlmError::provider(
            LlmFailureKind::RateLimited { retry_after_ms: ms },
            None,
            None,
            None,
            None,
            None,
        )
    }

    #[tokio::test(start_paused = true)]
    async fn v045_remaining_milliseconds_round_up() {
        let entry = CooldownEntry {
            observed_at: Instant::now(),
            duration_ms: 1,
        };
        tokio::time::advance(Duration::from_micros(999)).await;
        assert_eq!(entry.remaining_ms(Instant::now()), 1);
        tokio::time::advance(Duration::from_micros(1)).await;
        assert_eq!(entry.remaining_ms(Instant::now()), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn v045_concurrent_selection_scans_a_full_round() {
        let pool = std::sync::Arc::new(pool());
        let routes = vec![LlmRoute::new("p", "p", "m").with_credential_pool((*pool).clone())];
        let state = std::sync::Arc::new(CredentialCooldownState::new(
            CredentialCooldownPolicy::default(),
            &routes,
        ));
        state.record_failure(
            0,
            &pool,
            &CredentialRef::Env { name: "A".into() },
            &rate(Some(u64::MAX)),
        );
        let mut tasks = Vec::new();
        for _ in 0..16 {
            let pool = pool.clone();
            let state = state.clone();
            tasks.push(tokio::spawn(async move {
                for _ in 0..64 {
                    assert!(matches!(state.select(0, &pool, None),
                        CooldownSelection::Ready(CredentialRef::Env { name }) if name == "B"));
                    tokio::task::yield_now().await;
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(state.entries.lock().unwrap()[0].len(), 3);
    }
    #[test]
    fn v045_policy_is_explicit_and_validated() {
        let defaults = CredentialCooldownPolicy::default();
        assert_eq!(defaults.rate_limit_cooldown_ms, 30_000);
        assert_eq!(defaults.auth_rejected_cooldown_ms, 60_000);
        assert!(ReliableLlmDriverBuilder::new(())
            .routes(vec![LlmRoute::new("p", "p", "m")])
            .build()
            .is_ok());
        for (rate_ms, auth_ms) in [(0, 1), (1, 0), (u64::MAX, 1), (1, u64::MAX)] {
            let result = ReliableLlmDriverBuilder::new(())
                .routes(vec![LlmRoute::new("p", "p", "m")])
                .credential_cooldown(CredentialCooldownPolicy {
                    rate_limit_cooldown_ms: rate_ms,
                    auth_rejected_cooldown_ms: auth_ms,
                })
                .build();
            assert!(matches!(result, Err(LlmError::Unsupported { .. })));
        }
        assert!(ReliableLlmDriverBuilder::new(())
            .routes(vec![LlmRoute::new("p", "p", "m")])
            .credential_cooldown(CredentialCooldownPolicy {
                rate_limit_cooldown_ms: u64::from(u32::MAX),
                auth_rejected_cooldown_ms: 1,
            })
            .build()
            .is_ok());
    }
    #[tokio::test(start_paused = true)]
    async fn v045_duplicates_share_expiry_and_recover_at_boundary() {
        let pool = pool();
        let routes = vec![LlmRoute::new("p", "p", "m").with_credential_pool(pool.clone())];
        let state = CredentialCooldownState::new(
            CredentialCooldownPolicy {
                rate_limit_cooldown_ms: 10,
                auth_rejected_cooldown_ms: 20,
            },
            &routes,
        );
        let a = CredentialRef::Env { name: "A".into() };
        assert!(state.record_failure(0, &pool, &a, &rate(None)));
        for _ in 0..8 {
            assert!(matches!(state.select(0, &pool, None),
                CooldownSelection::Ready(CredentialRef::Env { name }) if name == "B"));
        }
        tokio::time::advance(Duration::from_millis(9)).await;
        assert!(state.is_cooling(0, &pool, &a));
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(!state.is_cooling(0, &pool, &a));
    }
    #[tokio::test(start_paused = true)]
    async fn v045_long_hint_is_not_truncated_or_shortened() {
        let pool = pool();
        let routes = vec![LlmRoute::new("p", "p", "m").with_credential_pool(pool.clone())];
        let state = CredentialCooldownState::new(CredentialCooldownPolicy::default(), &routes);
        let a = CredentialRef::Env { name: "A".into() };
        state.record_failure(0, &pool, &a, &rate(Some(u64::MAX)));
        tokio::time::advance(Duration::from_millis(1)).await;
        state.record_failure(0, &pool, &a, &rate(Some(1)));
        assert!(state.is_cooling(0, &pool, &a));
        let rows = state.entries.lock().unwrap();
        assert_eq!(rows[0][0].as_ref().unwrap().duration_ms, u64::MAX - 1);
        assert_eq!(rows[0].len(), 3);
        assert_eq!(rows.len(), 1);
    }
    #[tokio::test(start_paused = true)]
    async fn v045_state_ignores_noncredential_failures_and_none_ref() {
        let pool = pool();
        let routes = vec![LlmRoute::new("p", "p", "m").with_credential_pool(pool.clone())];
        let state = CredentialCooldownState::new(CredentialCooldownPolicy::default(), &routes);
        let a = CredentialRef::Env { name: "A".into() };
        for kind in [
            LlmFailureKind::AuthMissing,
            LlmFailureKind::QuotaExceeded,
            LlmFailureKind::Transient,
            LlmFailureKind::ProviderOverloaded,
            LlmFailureKind::ContextOverflow,
            LlmFailureKind::SchemaMismatch,
            LlmFailureKind::InvalidRequest,
            LlmFailureKind::UnsupportedFeature,
            LlmFailureKind::NonRetryable,
        ] {
            let error = LlmError::provider(kind, None, None, Some(429), None, Some(500));
            assert!(!state.record_failure(0, &pool, &a, &error));
            assert!(!state.is_cooling(0, &pool, &a));
        }
        for error in [
            LlmError::cancelled("cancel"),
            LlmError::deadline_exceeded(5),
            LlmError::unsupported("unsupported"),
        ] {
            assert!(!state.record_failure(0, &pool, &a, &error));
        }
        let none = CredentialPool::new(vec![CredentialRef::None]);
        let routes = vec![LlmRoute::new("p", "p", "m").with_credential_pool(none.clone())];
        let state = CredentialCooldownState::new(CredentialCooldownPolicy::default(), &routes);
        assert!(!state.record_failure(0, &none, &CredentialRef::None, &rate(None)));
        assert!(matches!(
            state.select(0, &none, None),
            CooldownSelection::Ready(CredentialRef::None)
        ));
    }
    #[tokio::test(start_paused = true)]
    async fn v045_slots_are_isolated_by_route_and_driver_without_secret_keys() {
        let secret = CredentialRef::InlineSecret {
            value: "test-only-secret-A".into(),
        };
        let pool = CredentialPool::new(vec![secret.clone(), secret.clone()]);
        let routes = vec![
            LlmRoute::new("same", "p", "m").with_credential_pool(pool.clone()),
            LlmRoute::new("same", "p", "m").with_credential_pool(pool.clone()),
        ];
        let state = CredentialCooldownState::new(CredentialCooldownPolicy::default(), &routes);
        let other = CredentialCooldownState::new(CredentialCooldownPolicy::default(), &routes);
        state.record_failure(0, &pool, &secret, &rate(None));
        assert!(matches!(
            state.select(0, &pool, None),
            CooldownSelection::Unavailable {
                retry_after_ms: Some(30_000)
            }
        ));
        assert!(matches!(
            state.select(1, &pool, None),
            CooldownSelection::Ready(_)
        ));
        assert!(matches!(
            other.select(0, &pool, None),
            CooldownSelection::Ready(_)
        ));
        assert!(!format!("{state:?} {pool:?}").contains("test-only-secret-A"));
    }
}
