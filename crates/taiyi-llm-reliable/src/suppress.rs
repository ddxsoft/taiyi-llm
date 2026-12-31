use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use tokio::time::Instant;

fn saturating_deadline(duration: Duration) -> Instant {
    let now = Instant::now();
    now.checked_add(duration)
        .or_else(|| now.checked_add(Duration::from_millis(u64::from(u32::MAX))))
        .unwrap_or(now)
}

#[derive(Debug, Clone, Copy)]
enum SuppressEntry {
    Manual,
    Until(Instant),
    HalfOpenProbing { probe_id: u64 },
}

#[derive(Debug)]
pub(crate) enum RouteAvailability {
    Available,
    Probe(HalfOpenProbeGuard),
    Suppressed,
}

#[derive(Debug)]
pub(crate) struct HalfOpenProbeGuard {
    registry: Arc<ProfileSuppressRegistry>,
    route_id: String,
    probe_id: u64,
    expired_at: Instant,
    resolved: bool,
}

impl HalfOpenProbeGuard {
    pub(crate) fn mark_succeeded(mut self) {
        self.resolved = true;
        let mut entries = self
            .registry
            .suppressed_until
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if matches!(
            entries.get(&self.route_id),
            Some(SuppressEntry::HalfOpenProbing { probe_id }) if *probe_id == self.probe_id
        ) {
            entries.remove(&self.route_id);
        }
    }

    pub(crate) fn mark_failed_resuppress(mut self, ttl: Option<Duration>) {
        self.resolved = true;
        let mut entries = self
            .registry
            .suppressed_until
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if matches!(
            entries.get(&self.route_id),
            Some(SuppressEntry::HalfOpenProbing { probe_id }) if *probe_id == self.probe_id
        ) {
            let next = match ttl {
                Some(duration) => SuppressEntry::Until(saturating_deadline(duration)),
                None => SuppressEntry::Manual,
            };
            entries.insert(self.route_id.clone(), next);
        }
    }
}

impl Drop for HalfOpenProbeGuard {
    fn drop(&mut self) {
        if self.resolved {
            return;
        }
        let mut entries = self
            .registry
            .suppressed_until
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if matches!(
            entries.get(&self.route_id),
            Some(SuppressEntry::HalfOpenProbing { probe_id }) if *probe_id == self.probe_id
        ) {
            entries.insert(self.route_id.clone(), SuppressEntry::Until(self.expired_at));
        }
    }
}

#[derive(Debug, Default)]
pub struct ProfileSuppressRegistry {
    suppressed_until: Mutex<BTreeMap<String, SuppressEntry>>,
    next_probe_id: AtomicU64,
}

impl ProfileSuppressRegistry {
    pub async fn suppress(&self, route_id: impl Into<String>, ttl: Duration) {
        self.suppressed_until
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                route_id.into(),
                SuppressEntry::Until(saturating_deadline(ttl)),
            );
    }

    /// Suppresses until explicitly cleared, independent of time.
    pub async fn suppress_manual(&self, route_id: impl Into<String>) {
        self.suppressed_until
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(route_id.into(), SuppressEntry::Manual);
    }

    /// Reports whether the route is currently suppressed or has an active half-open probe.
    /// Does not mutate expired TTL entries so half-open single-probe admission remains intact.
    pub async fn is_suppressed(&self, route_id: &str) -> bool {
        let now = Instant::now();
        let suppressed_until = self
            .suppressed_until
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        match suppressed_until.get(route_id).copied() {
            Some(SuppressEntry::Manual) | Some(SuppressEntry::HalfOpenProbing { .. }) => true,
            Some(SuppressEntry::Until(expires_at)) => expires_at > now,
            None => false,
        }
    }

    pub async fn clear(&self, route_id: &str) {
        self.suppressed_until
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(route_id);
    }

    pub(crate) fn try_acquire_route(
        self: &Arc<Self>,
        route_id: &str,
        half_open_enabled: bool,
    ) -> RouteAvailability {
        let now = Instant::now();
        let mut entries = self
            .suppressed_until
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        match entries.get(route_id).copied() {
            None => RouteAvailability::Available,
            Some(SuppressEntry::Manual) | Some(SuppressEntry::HalfOpenProbing { .. }) => {
                RouteAvailability::Suppressed
            }
            Some(SuppressEntry::Until(expires_at)) if expires_at > now => {
                RouteAvailability::Suppressed
            }
            Some(SuppressEntry::Until(expired_at)) => {
                if !half_open_enabled {
                    entries.remove(route_id);
                    RouteAvailability::Available
                } else {
                    let probe_id = self.next_probe_id.fetch_add(1, Ordering::Relaxed) + 1;
                    entries.insert(
                        route_id.to_string(),
                        SuppressEntry::HalfOpenProbing { probe_id },
                    );
                    RouteAvailability::Probe(HalfOpenProbeGuard {
                        registry: Arc::clone(self),
                        route_id: route_id.to_string(),
                        probe_id,
                        expired_at,
                        resolved: false,
                    })
                }
            }
        }
    }
}
