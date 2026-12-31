use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmRequest,
    LlmRequestMetadata, LlmResponse,
};
use taiyi_llm_reliable::{
    FallbackRevertPolicy, LlmDriverFactory, LlmFallbackPolicy, LlmRoute, ProfileSuppressRegistry,
    ReliableLlmDriverBuilder,
};
use tokio::sync::Notify;

fn empty_request() -> LlmRequest {
    LlmRequest {
        messages: Vec::new(),
        system: None,
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
        ..Default::default()
    }
}

#[derive(Clone)]
struct ControlledFactory {
    primary_calls: Arc<AtomicUsize>,
    secondary_calls: Arc<AtomicUsize>,
    primary_fail: Arc<AtomicBool>,
    probe_entered: Arc<Notify>,
    probe_release: Arc<Notify>,
    gate_primary: Arc<AtomicBool>,
}

#[async_trait::async_trait]
impl LlmDriverFactory for ControlledFactory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        Ok(Arc::new(ControlledDriver {
            route_id: route.route_id.clone(),
            factory: self.clone(),
        }))
    }
}

struct ControlledDriver {
    route_id: String,
    factory: ControlledFactory,
}

#[async_trait::async_trait]
impl LlmDriver for ControlledDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        if self.route_id == "primary" {
            self.factory.primary_calls.fetch_add(1, Ordering::SeqCst);
            if self.factory.gate_primary.load(Ordering::SeqCst) {
                self.factory.probe_entered.notify_one();
                self.factory.probe_release.notified().await;
            }
            if self.factory.primary_fail.load(Ordering::SeqCst) {
                return Err(LlmError::provider(
                    LlmFailureKind::Transient,
                    Some("p1".into()),
                    Some("m1".into()),
                    Some(503),
                    None,
                    None,
                ));
            }
        } else {
            self.factory.secondary_calls.fetch_add(1, Ordering::SeqCst);
        }

        Ok(LlmResponse {
            message: LlmAssistantMessage {
                content: vec![LlmContentBlock::Text(self.route_id.clone())],
                tool_calls: Vec::new(),
            },
            usage: None,
            finish_reason: None,
            raw_provider_response: None,
        })
    }
}

#[tokio::test(start_paused = true)]
async fn half_open_allows_only_one_probe_and_recovers_on_success() {
    let factory = ControlledFactory {
        primary_calls: Arc::new(AtomicUsize::new(0)),
        secondary_calls: Arc::new(AtomicUsize::new(0)),
        primary_fail: Arc::new(AtomicBool::new(true)),
        probe_entered: Arc::new(Notify::new()),
        probe_release: Arc::new(Notify::new()),
        gate_primary: Arc::new(AtomicBool::new(false)),
    };
    let suppress = Arc::new(ProfileSuppressRegistry::default());
    let driver = Arc::new(
        ReliableLlmDriverBuilder::new(factory.clone())
            .routes(vec![
                LlmRoute::new("primary", "p1", "m1"),
                LlmRoute::new("secondary", "p2", "m2"),
            ])
            .policy(LlmFallbackPolicy {
                max_attempts_per_route: 1,
                suppress_ttl_ms: 1_000,
                revert_policy: FallbackRevertPolicy::AfterTtlMs(1_000),
                ..LlmFallbackPolicy::default()
            })
            .suppress_registry(suppress)
            .half_open_probe(true)
            .build()
            .unwrap(),
    );

    // 1. Primary fails -> suppressed for 1_000ms, falls back to secondary
    let first = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        first.message.content,
        vec![LlmContentBlock::Text("secondary".into())]
    );
    assert_eq!(factory.primary_calls.load(Ordering::SeqCst), 1);

    // 2. Advance past TTL, gate primary, flip primary back to healthy
    tokio::time::advance(Duration::from_millis(1_001)).await;
    factory.primary_fail.store(false, Ordering::SeqCst);
    factory.gate_primary.store(true, Ordering::SeqCst);

    let d1 = driver.clone();
    let probe_task = tokio::spawn(async move { d1.complete(empty_request()).await });
    factory.probe_entered.notified().await;

    // Concurrent call while probe is in flight MUST skip primary and hit secondary!
    let concurrent = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        concurrent.message.content,
        vec![LlmContentBlock::Text("secondary".into())]
    );
    assert_eq!(factory.primary_calls.load(Ordering::SeqCst), 2);
    assert_eq!(factory.secondary_calls.load(Ordering::SeqCst), 2);

    // Release probe -> succeeds -> circuit closes!
    factory.gate_primary.store(false, Ordering::SeqCst);
    factory.probe_release.notify_one();
    let probe_res = probe_task.await.unwrap().unwrap();
    assert_eq!(
        probe_res.message.content,
        vec![LlmContentBlock::Text("primary".into())]
    );

    // Subsequent calls go straight to primary again
    let after = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        after.message.content,
        vec![LlmContentBlock::Text("primary".into())]
    );
    assert_eq!(factory.primary_calls.load(Ordering::SeqCst), 3);
}

#[tokio::test(start_paused = true)]
async fn dropped_half_open_probe_releases_slot_for_next_caller() {
    let factory = ControlledFactory {
        primary_calls: Arc::new(AtomicUsize::new(0)),
        secondary_calls: Arc::new(AtomicUsize::new(0)),
        primary_fail: Arc::new(AtomicBool::new(true)),
        probe_entered: Arc::new(Notify::new()),
        probe_release: Arc::new(Notify::new()),
        gate_primary: Arc::new(AtomicBool::new(false)),
    };
    let driver = Arc::new(
        ReliableLlmDriverBuilder::new(factory.clone())
            .routes(vec![
                LlmRoute::new("primary", "p1", "m1"),
                LlmRoute::new("secondary", "p2", "m2"),
            ])
            .policy(LlmFallbackPolicy {
                max_attempts_per_route: 1,
                suppress_ttl_ms: 1_000,
                revert_policy: FallbackRevertPolicy::AfterTtlMs(1_000),
                ..LlmFallbackPolicy::default()
            })
            .half_open_probe(true)
            .build()
            .unwrap(),
    );

    // Suppress primary
    let _ = driver.complete(empty_request()).await.unwrap();
    tokio::time::advance(Duration::from_millis(1_001)).await;
    factory.primary_fail.store(false, Ordering::SeqCst);
    factory.gate_primary.store(true, Ordering::SeqCst);

    // Start probe then abort (drop) it mid-flight
    let d1 = driver.clone();
    let probe_task = tokio::spawn(async move { d1.complete(empty_request()).await });
    factory.probe_entered.notified().await;
    probe_task.abort();
    let _ = probe_task.await;

    // Next caller must be able to probe primary immediately (no deadlock)
    factory.gate_primary.store(false, Ordering::SeqCst);
    let next = driver.complete(empty_request()).await.unwrap();
    assert_eq!(
        next.message.content,
        vec![LlmContentBlock::Text("primary".into())]
    );
}

#[tokio::test(start_paused = true)]
async fn failed_probe_resuppresses_and_is_suppressed_query_does_not_defeat_half_open() {
    let factory = ControlledFactory {
        primary_calls: Arc::new(AtomicUsize::new(0)),
        secondary_calls: Arc::new(AtomicUsize::new(0)),
        primary_fail: Arc::new(AtomicBool::new(true)),
        probe_entered: Arc::new(Notify::new()),
        probe_release: Arc::new(Notify::new()),
        gate_primary: Arc::new(AtomicBool::new(false)),
    };
    let suppress = Arc::new(ProfileSuppressRegistry::default());
    let driver = Arc::new(
        ReliableLlmDriverBuilder::new(factory.clone())
            .routes(vec![
                LlmRoute::new("primary", "p1", "m1"),
                LlmRoute::new("secondary", "p2", "m2"),
            ])
            .policy(LlmFallbackPolicy {
                max_attempts_per_route: 1,
                suppress_ttl_ms: 1_000,
                revert_policy: FallbackRevertPolicy::AfterTtlMs(1_000),
                ..LlmFallbackPolicy::default()
            })
            .suppress_registry(suppress.clone())
            .half_open_probe(true)
            .build()
            .unwrap(),
    );

    // 1. Suppress primary
    let _ = driver.complete(empty_request()).await.unwrap();
    assert_eq!(factory.primary_calls.load(Ordering::SeqCst), 1);

    // 2. Advance past TTL and query `is_suppressed`: must return false WITHOUT deleting entry
    tokio::time::advance(Duration::from_millis(1_001)).await;
    assert!(!suppress.is_suppressed("primary").await);

    // 3. Probe fails -> re-suppressed for another 1_000ms
    let _ = driver.complete(empty_request()).await.unwrap();
    assert_eq!(factory.primary_calls.load(Ordering::SeqCst), 2);
    assert!(suppress.is_suppressed("primary").await);

    // 4. Advance past TTL, gate probe, operator calls suppress_manual while probe is in flight
    tokio::time::advance(Duration::from_millis(1_001)).await;
    factory.gate_primary.store(true, Ordering::SeqCst);
    let d1 = driver.clone();
    let probe_task = tokio::spawn(async move { d1.complete(empty_request()).await });
    factory.probe_entered.notified().await;

    suppress.suppress_manual("primary").await;
    factory.gate_primary.store(false, Ordering::SeqCst);
    factory.probe_release.notify_one();
    let _ = probe_task.await.unwrap().unwrap();

    // Even after advancing far past TTL, Manual suppression must NOT have been overwritten
    tokio::time::advance(Duration::from_secs(3600)).await;
    assert!(suppress.is_suppressed("primary").await);
}
