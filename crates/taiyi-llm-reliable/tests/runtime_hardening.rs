use futures_util::{stream, Stream, StreamExt};
use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
use taiyi_llm_core::*;
use taiyi_llm_reliable::*;

fn request() -> LlmRequest {
    LlmRequest {
        messages: vec![],
        system: None,
        tools: vec![],
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: Default::default(),
    }
}
fn response() -> LlmResponse {
    LlmResponse {
        message: LlmAssistantMessage {
            content: vec![],
            tool_calls: vec![],
        },
        usage: None,
        finish_reason: None,
        raw_provider_response: None,
    }
}
fn error(kind: LlmFailureKind) -> LlmError {
    LlmError::provider(kind, None, None, None, None, None)
}
fn refs() -> CredentialPool {
    CredentialPool::new(vec![
        CredentialRef::Env { name: "A".into() },
        CredentialRef::Env { name: "B".into() },
    ])
}
fn policy() -> LlmFallbackPolicy {
    LlmFallbackPolicy {
        base_backoff_ms: 0,
        max_backoff_ms: 0,
        suppress_ttl_ms: 1,
        ..Default::default()
    }
}
#[derive(Clone)]
enum Mode {
    Credential(LlmFailureKind),
    Missing,
    Cancel,
    Transient,
    Gate(Arc<tokio::sync::Notify>, Arc<AtomicUsize>),
    Partial,
    Empty,
    FirstFailure {
        kind: LlmFailureKind,
        retry_after_ms: Option<u64>,
        at_factory: bool,
    },
}
#[derive(Clone)]
struct Factory {
    mode: Mode,
    log: CredentialLog,
    calls: Arc<AtomicUsize>,
}
type CredentialLog = Arc<Mutex<Vec<(String, Option<CredentialRef>)>>>;
impl Factory {
    fn new(mode: Mode) -> Self {
        Self {
            mode,
            log: Default::default(),
            calls: Default::default(),
        }
    }
}
struct Driver {
    mode: Mode,
    primary: bool,
    credential: Option<CredentialRef>,
    calls: Arc<AtomicUsize>,
}
#[async_trait::async_trait]
impl LlmDriverFactory for Factory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        // Exactly how both real host factories resolve the route's reference.
        let credential = route
            .credential_pool
            .as_ref()
            .and_then(CredentialPool::next_ref);
        self.log
            .lock()
            .unwrap()
            .push((route.route_id.clone(), credential.clone()));
        if let Mode::FirstFailure {
            kind,
            retry_after_ms,
            at_factory: true,
        } = &self.mode
        {
            if route.route_id == "p" && self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(correction_error(kind, *retry_after_ms));
            }
        }
        if route.route_id == "p" && matches!(self.mode, Mode::Missing) {
            return Err(error(LlmFailureKind::AuthMissing));
        }
        Ok(Arc::new(Driver {
            mode: self.mode.clone(),
            primary: route.route_id == "p",
            credential,
            calls: self.calls.clone(),
        }))
    }
}
impl Driver {
    fn outcome(&self) -> Result<LlmResponse, LlmError> {
        if !self.primary {
            return Ok(response());
        }
        match &self.mode {
            Mode::FirstFailure {
                kind,
                retry_after_ms,
                at_factory: false,
            } if self.calls.fetch_add(1, Ordering::SeqCst) == 0 => {
                Err(correction_error(kind, *retry_after_ms))
            }
            Mode::Credential(kind)
                if self.credential != Some(CredentialRef::Env { name: "B".into() }) =>
            {
                Err(error(kind.clone()))
            }
            Mode::Cancel => Err(LlmError::Cancelled {
                message: "cancelled".into(),
            }),
            Mode::Transient if self.calls.fetch_add(1, Ordering::SeqCst) == 0 => {
                Err(error(LlmFailureKind::Transient))
            }
            _ => Ok(response()),
        }
    }
}
struct DropGuard(Arc<AtomicUsize>);
impl Drop for DropGuard {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}
#[async_trait::async_trait]
impl LlmDriver for Driver {
    async fn complete(&self, _: LlmRequest) -> Result<LlmResponse, LlmError> {
        self.outcome()
    }
    fn stream(
        &self,
        _: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>> {
        if self.primary {
            match &self.mode {
                Mode::Gate(notify, dropped) => {
                    let notify = notify.clone();
                    let guard = DropGuard(dropped.clone());
                    return Box::pin(
                        stream::once(async { Ok(LlmStreamEvent::MessageStart) }).chain(
                            stream::once(async move {
                                let _guard = guard;
                                notify.notified().await;
                                Ok(LlmStreamEvent::MessageEnd {
                                    finish_reason: None,
                                })
                            }),
                        ),
                    );
                }
                Mode::Partial => {
                    return Box::pin(stream::iter(vec![
                        Ok(LlmStreamEvent::MessageStart),
                        Err(error(LlmFailureKind::Transient)),
                    ]))
                }
                Mode::Empty => return Box::pin(stream::empty()),
                _ => {}
            }
        }
        match self.outcome() {
            Ok(_) => Box::pin(stream::iter(vec![
                Ok(LlmStreamEvent::MessageStart),
                Ok(LlmStreamEvent::MessageEnd {
                    finish_reason: None,
                }),
            ])),
            Err(e) => Box::pin(stream::once(async { Err(e) })),
        }
    }
}
fn routes() -> Vec<LlmRoute> {
    vec![
        LlmRoute::new("p", "p", "m").with_credential_pool(refs()),
        LlmRoute::new("q", "q", "m"),
    ]
}

#[tokio::test]
async fn reliable_yields_before_upstream_end_and_drop_releases_stream() {
    let dropped = Arc::new(AtomicUsize::new(0));
    let factory = Factory::new(Mode::Gate(
        Arc::new(tokio::sync::Notify::new()),
        dropped.clone(),
    ));
    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(routes())
        .policy(policy())
        .build()
        .unwrap();
    let mut events = driver.stream(request());
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(1), events.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
        LlmStreamEvent::MessageStart
    );
    drop(events);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn credentials_are_actually_changed_on_auth_and_rate_limit() {
    for kind in [
        LlmFailureKind::AuthRejected,
        LlmFailureKind::RateLimited {
            retry_after_ms: None,
        },
    ] {
        for streaming in [false, true] {
            let factory = Factory::new(Mode::Credential(kind.clone()));
            let log = factory.log.clone();
            let sink = Arc::new(RecordingFallbackEventSink::default());
            let driver = ReliableLlmDriverBuilder::new(factory)
                .routes(routes())
                .policy(policy())
                .event_sink(sink.clone())
                .build()
                .unwrap();
            if streaming {
                assert!(driver
                    .stream(request())
                    .collect::<Vec<_>>()
                    .await
                    .iter()
                    .all(Result::is_ok));
            } else {
                driver.complete(request()).await.unwrap();
            }
            let issued = log.lock().unwrap();
            assert_eq!(issued.len(), 2);
            assert!(issued.iter().all(|(r, _)| r == "p"), "{issued:?}");
            assert_eq!(issued[0].1, Some(CredentialRef::Env { name: "A".into() }));
            assert_eq!(issued[1].1, Some(CredentialRef::Env { name: "B".into() }));
            assert!(sink.events()[0].credential_rotated);
        }
    }
}

#[tokio::test]
async fn transient_retries_preserve_credential_and_factory_errors_fallback() {
    for streaming in [false, true] {
        for missing in [false, true] {
            let factory = Factory::new(if missing {
                Mode::Missing
            } else {
                Mode::Transient
            });
            let log = factory.log.clone();
            let driver = ReliableLlmDriverBuilder::new(factory)
                .routes(routes())
                .policy(policy())
                .build()
                .unwrap();
            if streaming {
                assert!(driver
                    .stream(request())
                    .collect::<Vec<_>>()
                    .await
                    .iter()
                    .all(Result::is_ok));
            } else {
                driver.complete(request()).await.unwrap();
            }
            let log = log.lock().unwrap();
            if missing {
                assert_eq!(log.last().unwrap().0, "q");
            } else {
                assert!(log
                    .iter()
                    .all(|(_, r)| *r == Some(CredentialRef::Env { name: "A".into() })));
            }
        }
    }
}

#[tokio::test]
async fn cancelled_never_falls_back_or_suppresses_or_emits_failure() {
    for streaming in [false, true] {
        for pre_cancelled in [false, true] {
            let factory = Factory::new(Mode::Cancel);
            let log = factory.log.clone();
            let sink = Arc::new(RecordingFallbackEventSink::default());
            let suppress = Arc::new(ProfileSuppressRegistry::default());
            let driver = ReliableLlmDriverBuilder::new(factory)
                .routes(routes())
                .policy(policy())
                .event_sink(sink.clone())
                .suppress_registry(suppress.clone())
                .build()
                .unwrap();
            let mut req = request();
            if pre_cancelled {
                req.metadata.cancellation = Some(LlmCancellation { reason: None });
            }
            if streaming {
                let events = driver.stream(req).collect::<Vec<_>>().await;
                assert!(matches!(
                    events.as_slice(),
                    [Err(LlmError::Cancelled { .. })]
                ));
            } else {
                assert!(matches!(
                    driver.complete(req).await,
                    Err(LlmError::Cancelled { .. })
                ));
            }
            assert!(sink.events().is_empty());
            assert!(!suppress.is_suppressed("p").await);
            assert_eq!(log.lock().unwrap().len(), usize::from(!pre_cancelled));
        }
    }
}

#[tokio::test]
async fn partial_failure_does_not_replay_and_empty_stream_fails_over() {
    for partial in [true, false] {
        let factory = Factory::new(if partial { Mode::Partial } else { Mode::Empty });
        let log = factory.log.clone();
        let driver = ReliableLlmDriverBuilder::new(factory)
            .routes(routes())
            .policy(policy())
            .build()
            .unwrap();
        let events = driver.stream(request()).collect::<Vec<_>>().await;
        if partial {
            assert!(events[0].is_ok());
            assert!(events[1].is_err());
            assert_eq!(log.lock().unwrap().len(), 1);
        } else {
            assert!(events.iter().all(Result::is_ok));
            assert_eq!(log.lock().unwrap().last().unwrap().0, "q");
        }
    }
}

#[tokio::test]
async fn recovery_respects_manual_and_revert_ttl() {
    for manual in [true, false] {
        let factory = Factory::new(Mode::Missing);
        let registry = Arc::new(ProfileSuppressRegistry::default());
        let mut p = policy();
        p.revert_policy = if manual {
            FallbackRevertPolicy::ManualOnly
        } else {
            FallbackRevertPolicy::AfterTtlMs(100)
        };
        let driver = ReliableLlmDriverBuilder::new(factory)
            .routes(routes())
            .policy(p)
            .suppress_registry(registry.clone())
            .build()
            .unwrap();
        driver.complete(request()).await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(registry.is_suppressed("p").await);
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(registry.is_suppressed("p").await, manual);
        registry.clear("p").await;
        assert!(!registry.is_suppressed("p").await);
    }
}

#[test]
fn shared_pool_rotation_and_debug_and_zero_attempts() {
    let pool = refs();
    let clone = pool.clone();
    assert_eq!(
        pool.next_ref(),
        Some(CredentialRef::Env { name: "A".into() })
    );
    assert_eq!(
        clone.next_ref(),
        Some(CredentialRef::Env { name: "B".into() })
    );
    let pool = refs();
    pool.next_ref();
    assert_eq!(
        pool.rotate_after_failure(),
        Some(CredentialRef::Env { name: "B".into() })
    );
    let store = EnvCredentialStore::from_map([("K".into(), "secret-value".into())].into());
    assert!(!format!("{store:?}").contains("secret-value"));
    let mut p = policy();
    p.max_attempts_per_route = 0;
    assert!(ReliableLlmDriverBuilder::new(Factory::new(Mode::Missing))
        .routes(routes())
        .policy(p)
        .build()
        .is_err());
}

// A legal Clone need not share interior state. The runtime must own one factory.
#[derive(Default)]
struct SnapshotFactory(AtomicUsize);
impl Clone for SnapshotFactory {
    fn clone(&self) -> Self {
        Self(AtomicUsize::new(self.0.load(Ordering::SeqCst)))
    }
}
struct NumberDriver(usize);
#[async_trait::async_trait]
impl LlmDriverFactory for SnapshotFactory {
    async fn build_driver(&self, _: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        Ok(Arc::new(NumberDriver(
            self.0.fetch_add(1, Ordering::SeqCst),
        )))
    }
}
#[async_trait::async_trait]
impl LlmDriver for NumberDriver {
    async fn complete(&self, _: LlmRequest) -> Result<LlmResponse, LlmError> {
        let mut response = response();
        response
            .message
            .content
            .push(LlmContentBlock::Text(self.0.to_string()));
        Ok(response)
    }
    fn stream(
        &self,
        _: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>> {
        Box::pin(stream::iter(vec![
            Ok(LlmStreamEvent::MessageStart),
            Ok(LlmStreamEvent::TextDelta(self.0.to_string())),
            Ok(LlmStreamEvent::MessageEnd {
                finish_reason: None,
            }),
        ]))
    }
}
#[tokio::test]
async fn complete_retains_factory_state_across_calls() {
    let driver = ReliableLlmDriverBuilder::new(SnapshotFactory::default())
        .routes(vec![LlmRoute::new("p", "p", "m")])
        .build()
        .unwrap();
    for n in 0..2 {
        assert_eq!(
            driver.complete(request()).await.unwrap().message.content,
            vec![LlmContentBlock::Text(n.to_string())]
        );
    }
    for n in 2..4 {
        let events = driver.stream(request()).collect::<Vec<_>>().await;
        assert_eq!(
            events[1].as_ref().unwrap(),
            &LlmStreamEvent::TextDelta(n.to_string())
        );
    }
}

fn correction_error(kind: &LlmFailureKind, retry_after_ms: Option<u64>) -> LlmError {
    if matches!(kind, LlmFailureKind::UnsupportedFeature) {
        LlmError::unsupported("unsupported test request")
    } else {
        LlmError::provider(kind.clone(), None, None, None, None, retry_after_ms)
    }
}

async fn run_request(driver: &impl LlmDriver, streaming: bool) -> Result<(), LlmError> {
    if !streaming {
        driver.complete(request()).await?;
        return Ok(());
    }
    let mut ended = false;
    for item in driver.stream(request()).collect::<Vec<_>>().await {
        ended |= matches!(item?, LlmStreamEvent::MessageEnd { .. });
    }
    assert!(ended, "successful stream must include MessageEnd");
    Ok(())
}

#[tokio::test]
async fn v043_request_failures_do_not_poison_later_requests() {
    for kind in [
        LlmFailureKind::ContextOverflow,
        LlmFailureKind::SchemaMismatch,
        LlmFailureKind::NonRetryable,
        LlmFailureKind::InvalidRequest,
        LlmFailureKind::UnsupportedFeature,
    ] {
        for streaming in [false, true] {
            for at_factory in [false, true] {
                let factory = Factory::new(Mode::FirstFailure {
                    kind: kind.clone(),
                    retry_after_ms: None,
                    at_factory,
                });
                let log = factory.log.clone();
                let registry = Arc::new(ProfileSuppressRegistry::default());
                let driver = ReliableLlmDriverBuilder::new(factory)
                    .routes(routes())
                    .policy(LlmFallbackPolicy {
                        max_attempts_per_route: 1,
                        fallback_on_invalid_request: true,
                        ..policy()
                    })
                    .suppress_registry(registry.clone())
                    .build()
                    .unwrap();

                run_request(&driver, streaming).await.unwrap();
                assert!(!registry.is_suppressed("p").await, "{kind:?}");
                run_request(&driver, streaming).await.unwrap();
                let actual = log
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(route, _)| route.clone())
                    .collect::<Vec<_>>();
                assert_eq!(actual, vec!["p", "q", "p"], "{kind:?}");
            }
        }
    }
}

#[tokio::test]
async fn v043_health_failures_keep_manual_suppression() {
    for kind in [
        LlmFailureKind::AuthMissing,
        LlmFailureKind::AuthRejected,
        LlmFailureKind::QuotaExceeded,
        LlmFailureKind::Transient,
        LlmFailureKind::ProviderOverloaded,
        LlmFailureKind::RateLimited {
            retry_after_ms: None,
        },
    ] {
        for streaming in [false, true] {
            for at_factory in [false, true] {
                let factory = Factory::new(Mode::FirstFailure {
                    kind: kind.clone(),
                    retry_after_ms: None,
                    at_factory,
                });
                let log = factory.log.clone();
                let registry = Arc::new(ProfileSuppressRegistry::default());
                let driver = ReliableLlmDriverBuilder::new(factory)
                    .routes(routes())
                    .policy(LlmFallbackPolicy {
                        max_attempts_per_route: 1,
                        ..policy()
                    })
                    .suppress_registry(registry.clone())
                    .build()
                    .unwrap();

                run_request(&driver, streaming).await.unwrap();
                assert!(registry.is_suppressed("p").await, "{kind:?}");
                run_request(&driver, streaming).await.unwrap();
                let actual = log
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(route, _)| route.clone())
                    .collect::<Vec<_>>();
                assert_eq!(actual, vec!["p", "q", "q"], "{kind:?}");
                registry.clear("p").await;
                run_request(&driver, streaming).await.unwrap();
                assert_eq!(log.lock().unwrap().last().unwrap().0, "p");
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn v043_retry_after_exceeds_limit_skips_only_current_request() {
    for cap in [0, 100] {
        for (inner, outer) in [
            (Some(60_000), None),
            (None, Some(60_000)),
            (Some(20), Some(60_000)),
            (Some(u64::MAX), None),
        ] {
            for streaming in [false, true] {
                for at_factory in [false, true] {
                    let factory = Factory::new(Mode::FirstFailure {
                        kind: LlmFailureKind::RateLimited {
                            retry_after_ms: inner,
                        },
                        retry_after_ms: outer,
                        at_factory,
                    });
                    let log = factory.log.clone();
                    let pool = refs();
                    let registry = Arc::new(ProfileSuppressRegistry::default());
                    let sink = Arc::new(RecordingFallbackEventSink::default());
                    let driver = ReliableLlmDriverBuilder::new(factory)
                        .routes(vec![
                            LlmRoute::new("p", "p", "m").with_credential_pool(pool.clone()),
                            LlmRoute::new("q", "q", "m"),
                        ])
                        .policy(LlmFallbackPolicy {
                            base_backoff_ms: 10,
                            max_backoff_ms: cap,
                            ..policy()
                        })
                        .event_sink(sink.clone())
                        .suppress_registry(registry.clone())
                        .build()
                        .unwrap();
                    let start = tokio::time::Instant::now();
                    run_request(&driver, streaming).await.unwrap();
                    assert_eq!(start.elapsed(), Duration::ZERO);
                    let issued = log.lock().unwrap().clone();
                    assert_eq!(issued.len(), 2);
                    assert_eq!(issued[0].0, "p");
                    assert_eq!(issued[0].1, Some(CredentialRef::Env { name: "A".into() }));
                    assert_eq!(issued[1].0, "q");
                    assert!(!registry.is_suppressed("p").await);
                    assert_eq!(
                        pool.next_ref(),
                        Some(CredentialRef::Env { name: "B".into() })
                    );
                    let events = sink.events();
                    assert_eq!(events.len(), 2);
                    assert_eq!(events[0].kind, LlmFallbackEventKind::RouteFailed);
                    assert!(!events[0].credential_rotated);
                    assert_eq!(events[1].kind, LlmFallbackEventKind::FallbackSelected);
                    run_request(&driver, streaming).await.unwrap();
                    assert_eq!(log.lock().unwrap().last().unwrap().0, "p");
                }
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn v043_retry_after_without_fallback_returns_original_error() {
    for streaming in [false, true] {
        for at_factory in [false, true] {
            let factory = Factory::new(Mode::FirstFailure {
                kind: LlmFailureKind::RateLimited {
                    retry_after_ms: Some(60_000),
                },
                retry_after_ms: Some(10),
                at_factory,
            });
            let log = factory.log.clone();
            let registry = Arc::new(ProfileSuppressRegistry::default());
            let driver = ReliableLlmDriverBuilder::new(factory)
                .routes(vec![
                    LlmRoute::new("p", "p", "m").with_credential_pool(refs())
                ])
                .policy(LlmFallbackPolicy {
                    max_backoff_ms: 100,
                    ..policy()
                })
                .suppress_registry(registry.clone())
                .build()
                .unwrap();
            let result = run_request(&driver, streaming).await;
            assert!(matches!(
                result,
                Err(LlmError::Provider {
                    kind: LlmFailureKind::RateLimited {
                        retry_after_ms: Some(60_000)
                    },
                    retry_after_ms: Some(10),
                    ..
                })
            ));
            assert_eq!(log.lock().unwrap().len(), 1);
            assert!(!registry.is_suppressed("p").await);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn v043_retry_after_waits_within_existing_limit() {
    for (inner, outer, base, cap, expected) in [
        (None, None, 10, 100, 10),
        (Some(0), Some(0), 10, 100, 10),
        (Some(80), Some(20), 10, 100, 80),
        (Some(10), Some(80), 10, 100, 80),
        (Some(20), None, 50, 100, 50),
        (Some(100), None, 10, 100, 100),
        (None, None, 0, 0, 0),
    ] {
        for streaming in [false, true] {
            for at_factory in [false, true] {
                let factory = Factory::new(Mode::FirstFailure {
                    kind: LlmFailureKind::RateLimited {
                        retry_after_ms: inner,
                    },
                    retry_after_ms: outer,
                    at_factory,
                });
                let log = factory.log.clone();
                let sink = Arc::new(RecordingFallbackEventSink::default());
                let driver = ReliableLlmDriverBuilder::new(factory)
                    .routes(vec![
                        LlmRoute::new("p", "p", "m").with_credential_pool(refs())
                    ])
                    .policy(LlmFallbackPolicy {
                        base_backoff_ms: base,
                        max_backoff_ms: cap,
                        ..policy()
                    })
                    .event_sink(sink.clone())
                    .build()
                    .unwrap();
                let start = tokio::time::Instant::now();
                run_request(&driver, streaming).await.unwrap();
                assert_eq!(start.elapsed(), Duration::from_millis(expected));
                let issued = log.lock().unwrap();
                assert_eq!(issued.len(), 2);
                assert!(issued.iter().all(|(route, _)| route == "p"));
                assert_eq!(issued[0].1, Some(CredentialRef::Env { name: "A".into() }));
                assert_eq!(issued[1].1, Some(CredentialRef::Env { name: "B".into() }));
                assert!(sink.events()[0].credential_rotated);
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn v043_exhausted_or_unrotatable_failures_keep_suppression() {
    for (kind, names, attempts) in [
        (
            LlmFailureKind::RateLimited {
                retry_after_ms: Some(60_000),
            },
            ["A", "B"],
            1,
        ),
        (LlmFailureKind::AuthRejected, ["A", "A"], 2),
    ] {
        for streaming in [false, true] {
            for at_factory in [false, true] {
                let factory = Factory::new(Mode::FirstFailure {
                    kind: kind.clone(),
                    retry_after_ms: Some(60_000),
                    at_factory,
                });
                let log = factory.log.clone();
                let pool = CredentialPool::new(
                    names
                        .into_iter()
                        .map(|name| CredentialRef::Env { name: name.into() })
                        .collect(),
                );
                let registry = Arc::new(ProfileSuppressRegistry::default());
                let sink = Arc::new(RecordingFallbackEventSink::default());
                let driver = ReliableLlmDriverBuilder::new(factory)
                    .routes(vec![
                        LlmRoute::new("p", "p", "m").with_credential_pool(pool.clone()),
                        LlmRoute::new("q", "q", "m"),
                    ])
                    .policy(LlmFallbackPolicy {
                        max_attempts_per_route: attempts,
                        max_backoff_ms: 100,
                        ..policy()
                    })
                    .event_sink(sink.clone())
                    .suppress_registry(registry.clone())
                    .build()
                    .unwrap();
                run_request(&driver, streaming).await.unwrap();
                assert_eq!(
                    log.lock()
                        .unwrap()
                        .iter()
                        .map(|(route, _)| route.clone())
                        .collect::<Vec<_>>(),
                    vec!["p", "q"]
                );
                assert!(registry.is_suppressed("p").await);
                assert!(!sink.events()[0].credential_rotated);
                assert_eq!(
                    pool.next_ref(),
                    Some(CredentialRef::Env {
                        name: names[1].into()
                    })
                );
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn v043_dropping_stream_during_retry_wait_stops_future_attempts() {
    let factory = Factory::new(Mode::FirstFailure {
        kind: LlmFailureKind::RateLimited {
            retry_after_ms: Some(80),
        },
        retry_after_ms: None,
        at_factory: false,
    });
    let log = factory.log.clone();
    let driver = ReliableLlmDriverBuilder::new(factory)
        .routes(routes())
        .policy(LlmFallbackPolicy {
            max_backoff_ms: 100,
            ..policy()
        })
        .build()
        .unwrap();
    let mut events = driver.stream(request());
    assert!(futures_util::poll!(events.next()).is_pending());
    assert_eq!(log.lock().unwrap().len(), 1);
    drop(events);
    tokio::time::advance(Duration::from_secs(1)).await;
    assert_eq!(log.lock().unwrap().len(), 1);
}
