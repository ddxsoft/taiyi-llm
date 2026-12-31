use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmRequest,
    LlmRequestMetadata, LlmResponse,
};
use taiyi_llm_reliable::{
    BackoffStrategy, LlmDriverFactory, LlmFallbackPolicy, LlmRoute, ReliableLlmDriverBuilder,
};
use tokio::time::Instant;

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
struct FailThenSucceedFactory {
    failures_remaining: Arc<AtomicUsize>,
    fail_kind: LlmFailureKind,
    timestamps: Arc<std::sync::Mutex<Vec<Instant>>>,
}

#[async_trait::async_trait]
impl LlmDriverFactory for FailThenSucceedFactory {
    async fn build_driver(&self, _route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        Ok(Arc::new(FailThenSucceedDriver {
            failures_remaining: self.failures_remaining.clone(),
            fail_kind: self.fail_kind.clone(),
            timestamps: self.timestamps.clone(),
        }))
    }
}

struct FailThenSucceedDriver {
    failures_remaining: Arc<AtomicUsize>,
    fail_kind: LlmFailureKind,
    timestamps: Arc<std::sync::Mutex<Vec<Instant>>>,
}

#[async_trait::async_trait]
impl LlmDriver for FailThenSucceedDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        self.timestamps.lock().unwrap().push(Instant::now());
        let prev = self.failures_remaining.load(Ordering::SeqCst);
        if prev > 0
            && self
                .failures_remaining
                .compare_exchange(prev, prev - 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            let retry_after = match &self.fail_kind {
                LlmFailureKind::RateLimited { retry_after_ms } => *retry_after_ms,
                _ => None,
            };
            return Err(LlmError::provider(
                self.fail_kind.clone(),
                Some("p".into()),
                Some("m".into()),
                Some(503),
                None,
                retry_after,
            ));
        }
        Ok(LlmResponse {
            message: LlmAssistantMessage {
                content: vec![LlmContentBlock::Text("ok".into())],
                tool_calls: Vec::new(),
            },
            usage: None,
            finish_reason: None,
            raw_provider_response: None,
        })
    }
}

#[test]
fn rejects_invalid_exponential_backoff_configurations() {
    for strategy in [
        BackoffStrategy::ExponentialWithJitter {
            base_ms: 0,
            max_ms: 100,
            jitter_ratio_bps: 0,
        },
        BackoffStrategy::ExponentialWithJitter {
            base_ms: 200,
            max_ms: 100,
            jitter_ratio_bps: 0,
        },
        BackoffStrategy::ExponentialWithJitter {
            base_ms: 10,
            max_ms: 100,
            jitter_ratio_bps: 10_001,
        },
    ] {
        let res = ReliableLlmDriverBuilder::new(())
            .routes(vec![LlmRoute::new("r1", "p", "m")])
            .backoff_strategy(strategy)
            .build();
        assert!(matches!(res, Err(LlmError::Unsupported { .. })));
    }
}

#[tokio::test(start_paused = true)]
async fn deterministic_exponential_backoff_doubles_and_caps_at_max() {
    let timestamps = Arc::new(std::sync::Mutex::new(Vec::new()));
    let factory = FailThenSucceedFactory {
        failures_remaining: Arc::new(AtomicUsize::new(3)),
        fail_kind: LlmFailureKind::Transient,
        timestamps: timestamps.clone(),
    };
    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("r1", "p", "m")])
        .policy(LlmFallbackPolicy {
            max_attempts_per_route: 4,
            ..LlmFallbackPolicy::default()
        })
        .backoff_strategy(BackoffStrategy::ExponentialWithJitter {
            base_ms: 100,
            max_ms: 250,
            jitter_ratio_bps: 0,
        })
        .build()
        .unwrap();

    driver.complete(empty_request()).await.unwrap();

    let times = timestamps.lock().unwrap().clone();
    assert_eq!(times.len(), 4);
    assert_eq!(times[1] - times[0], Duration::from_millis(100));
    assert_eq!(times[2] - times[1], Duration::from_millis(200));
    assert_eq!(times[3] - times[2], Duration::from_millis(250));
}

#[tokio::test(start_paused = true)]
async fn equal_jitter_stays_within_configured_ratio_bounds() {
    let timestamps = Arc::new(std::sync::Mutex::new(Vec::new()));
    let factory = FailThenSucceedFactory {
        failures_remaining: Arc::new(AtomicUsize::new(3)),
        fail_kind: LlmFailureKind::Transient,
        timestamps: timestamps.clone(),
    };
    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("r1", "p", "m")])
        .policy(LlmFallbackPolicy {
            max_attempts_per_route: 4,
            ..LlmFallbackPolicy::default()
        })
        .backoff_strategy(BackoffStrategy::ExponentialWithJitter {
            base_ms: 100,
            max_ms: 1_000,
            jitter_ratio_bps: 5_000,
        })
        .build()
        .unwrap();

    driver.complete(empty_request()).await.unwrap();

    let times = timestamps.lock().unwrap().clone();
    assert_eq!(times.len(), 4);
    let d1 = (times[1] - times[0]).as_millis() as u64;
    let d2 = (times[2] - times[1]).as_millis() as u64;
    let d3 = (times[3] - times[2]).as_millis() as u64;
    assert!((50..=100).contains(&d1), "d1={d1}");
    assert!((100..=200).contains(&d2), "d2={d2}");
    assert!((200..=400).contains(&d3), "d3={d3}");
}

#[tokio::test(start_paused = true)]
async fn exponential_backoff_honors_retry_after_and_rejects_excessive_max_ms() {
    assert!(matches!(
        ReliableLlmDriverBuilder::new(())
            .routes(vec![LlmRoute::new("r1", "p", "m")])
            .backoff_strategy(BackoffStrategy::ExponentialWithJitter {
                base_ms: 100,
                max_ms: u64::from(u32::MAX) + 1,
                jitter_ratio_bps: 0,
            })
            .build(),
        Err(LlmError::Unsupported { .. })
    ));

    // Retry-After hint <= max_ms is honored
    let timestamps = Arc::new(std::sync::Mutex::new(Vec::new()));
    let factory = FailThenSucceedFactory {
        failures_remaining: Arc::new(AtomicUsize::new(1)),
        fail_kind: LlmFailureKind::RateLimited {
            retry_after_ms: Some(350),
        },
        timestamps: timestamps.clone(),
    };
    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(vec![LlmRoute::new("r1", "p", "m")])
        .policy(LlmFallbackPolicy {
            max_attempts_per_route: 2,
            ..LlmFallbackPolicy::default()
        })
        .backoff_strategy(BackoffStrategy::ExponentialWithJitter {
            base_ms: 100,
            max_ms: 500,
            jitter_ratio_bps: 10_000,
        })
        .build()
        .unwrap();

    driver.complete(empty_request()).await.unwrap();
    let times = timestamps.lock().unwrap().clone();
    assert_eq!(times.len(), 2);
    assert_eq!(times[1] - times[0], Duration::from_millis(350));
}
