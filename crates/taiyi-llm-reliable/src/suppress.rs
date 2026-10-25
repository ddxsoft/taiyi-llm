use std::{collections::BTreeMap, time::Duration};

use tokio::{sync::Mutex, time::Instant};

#[derive(Debug, Default)]
pub struct ProfileSuppressRegistry {
    suppressed_until: Mutex<BTreeMap<String, Option<Instant>>>,
}

impl ProfileSuppressRegistry {
    pub async fn suppress(&self, route_id: impl Into<String>, ttl: Duration) {
        self.suppressed_until
            .lock()
            .await
            .insert(route_id.into(), Some(Instant::now() + ttl));
    }

    /// Suppresses until explicitly cleared, independent of time.
    pub async fn suppress_manual(&self, route_id: impl Into<String>) {
        self.suppressed_until
            .lock()
            .await
            .insert(route_id.into(), None);
    }

    pub async fn is_suppressed(&self, route_id: &str) -> bool {
        let now = Instant::now();
        let mut suppressed_until = self.suppressed_until.lock().await;

        match suppressed_until.get(route_id).copied() {
            Some(None) => true,
            Some(Some(expires_at)) if expires_at > now => true,
            Some(_) => {
                suppressed_until.remove(route_id);
                false
            }
            None => false,
        }
    }

    pub async fn clear(&self, route_id: &str) {
        self.suppressed_until.lock().await.remove(route_id);
    }
}
