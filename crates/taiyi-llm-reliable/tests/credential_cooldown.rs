use futures_util::{stream, Stream, StreamExt};
use std::{
    collections::VecDeque,
    pin::Pin,
    sync::{Arc, Mutex},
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
        ..Default::default()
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
fn pool(names: &[&str]) -> CredentialPool {
    CredentialPool::new(
        names
            .iter()
            .map(|name| CredentialRef::Env {
                name: (*name).into(),
            })
            .collect(),
    )
}
fn routes(pool: CredentialPool) -> Vec<LlmRoute> {
    vec![
        LlmRoute::new("p", "provider", "m").with_credential_pool(pool),
        LlmRoute::new("q", "fallback", "m"),
    ]
}
fn policy() -> LlmFallbackPolicy {
    LlmFallbackPolicy {
        max_attempts_per_route: 2,
        base_backoff_ms: 0,
        max_backoff_ms: 100,
        ..Default::default()
    }
}
fn rate() -> Outcome {
    Outcome::Fail {
        kind: LlmFailureKind::RateLimited {
            retry_after_ms: None,
        },
        hint: None,
        at_factory: false,
    }
}
fn failure(kind: LlmFailureKind, hint: Option<u64>) -> LlmError {
    LlmError::provider(kind, None, None, None, None, hint)
}
#[derive(Clone)]
enum Outcome {
    Pass,
    Fail {
        kind: LlmFailureKind,
        hint: Option<u64>,
        at_factory: bool,
    },
    Partial {
        first: LlmStreamEvent,
        kind: LlmFailureKind,
    },
    Wait {
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    },
}
async fn resolve(outcome: Outcome) -> Result<LlmResponse, LlmError> {
    match outcome {
        Outcome::Pass => Ok(response()),
        Outcome::Fail { kind, hint, .. } => Err(failure(kind, hint)),
        Outcome::Partial { kind, .. } => Err(failure(kind, None)),
        Outcome::Wait { started, release } => {
            started.notify_one();
            release.notified().await;
            Ok(response())
        }
    }
}
type Issued = Arc<Mutex<Vec<(String, Option<CredentialRef>)>>>;
#[derive(Clone)]
struct Factory {
    script: Arc<Mutex<VecDeque<Outcome>>>,
    issued: Issued,
}
struct Driver(Outcome);
#[async_trait::async_trait]
impl LlmDriverFactory for Factory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        let reference = route
            .credential_pool
            .as_ref()
            .and_then(CredentialPool::next_ref);
        self.issued
            .lock()
            .unwrap()
            .push((route.route_id.clone(), reference));
        let outcome = self
            .script
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(Outcome::Pass);
        if let Outcome::Fail {
            kind,
            hint,
            at_factory: true,
        } = &outcome
        {
            return Err(failure(kind.clone(), *hint));
        }
        Ok(Arc::new(Driver(outcome)))
    }
}
#[async_trait::async_trait]
impl LlmDriver for Driver {
    async fn complete(&self, _: LlmRequest) -> Result<LlmResponse, LlmError> {
        resolve(self.0.clone()).await
    }
    fn stream(
        &self,
        _: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>> {
        match self.0.clone() {
            Outcome::Partial { first, kind } => {
                Box::pin(stream::iter(vec![Ok(first), Err(failure(kind, None))]))
            }
            outcome => Box::pin(stream::once(async move {
                resolve(outcome).await.map(|_| LlmStreamEvent::MessageEnd {
                    finish_reason: None,
                })
            })),
        }
    }
}
struct Rig {
    driver: Arc<ReliableLlmDriver<Factory>>,
    issued: Issued,
    suppress: Arc<ProfileSuppressRegistry>,
    sink: Arc<RecordingFallbackEventSink>,
}
impl Rig {
    fn new(
        script: Vec<Outcome>,
        routes: Vec<LlmRoute>,
        enabled: bool,
        policy: LlmFallbackPolicy,
    ) -> Self {
        let issued: Issued = Default::default();
        let suppress = Arc::new(ProfileSuppressRegistry::default());
        let sink = Arc::new(RecordingFallbackEventSink::default());
        let factory = Factory {
            script: Arc::new(Mutex::new(script.into())),
            issued: issued.clone(),
        };
        let builder = ReliableLlmDriverBuilder::new(factory)
            .routes(routes)
            .policy(policy)
            .suppress_registry(suppress.clone())
            .event_sink(sink.clone());
        let builder = if enabled {
            builder.credential_cooldown(CredentialCooldownPolicy {
                rate_limit_cooldown_ms: 1_000,
                auth_rejected_cooldown_ms: 2_000,
            })
        } else {
            builder
        };
        Self {
            driver: Arc::new(builder.build().unwrap()),
            issued,
            suppress,
            sink,
        }
    }
    fn issued(&self) -> Vec<(String, Option<CredentialRef>)> {
        self.issued.lock().unwrap().clone()
    }
}

#[tokio::test(start_paused = true)]
async fn v045_cross_request_filter_is_opt_in() {
    for enabled in [false, true] {
        let rig = Rig::new(
            vec![rate(), Outcome::Pass, Outcome::Pass],
            routes(pool(&["A", "B"])),
            enabled,
            policy(),
        );
        rig.driver.complete(request()).await.unwrap();
        rig.driver.complete(request()).await.unwrap();
        let issued = rig.issued();
        assert_eq!(issued.len(), 3);
        let names: Vec<_> = issued
            .into_iter()
            .map(|(_, reference)| reference.unwrap())
            .collect();
        assert_eq!(
            names,
            vec![
                CredentialRef::Env { name: "A".into() },
                CredentialRef::Env { name: "B".into() },
                CredentialRef::Env {
                    name: (if enabled { "B" } else { "A" }).into()
                },
            ]
        );
        assert!(!rig.suppress.is_suppressed("p").await);
    }
}
#[tokio::test(start_paused = true)]
async fn v045_exhausted_auth_failure_recovers_without_route_clear() {
    for at_factory in [false, true] {
        let rig = Rig::new(
            vec![
                Outcome::Fail {
                    kind: LlmFailureKind::AuthRejected,
                    hint: None,
                    at_factory,
                },
                Outcome::Pass,
                Outcome::Pass,
                Outcome::Pass,
            ],
            routes(pool(&["A"])),
            true,
            LlmFallbackPolicy {
                max_attempts_per_route: 1,
                ..policy()
            },
        );
        rig.driver.complete(request()).await.unwrap();
        rig.driver.complete(request()).await.unwrap();
        assert!(!rig.suppress.is_suppressed("p").await);
        tokio::time::advance(Duration::from_millis(2_000)).await;
        rig.driver.complete(request()).await.unwrap();
        let ids: Vec<_> = rig.issued().into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, ["p", "q", "q", "p"]);
        assert_eq!(
            rig.sink
                .events()
                .iter()
                .filter(|event| event.kind == LlmFallbackEventKind::RouteFailed)
                .count(),
            1
        );
    }
}
#[tokio::test(start_paused = true)]
async fn v045_all_cooled_returns_local_hint_without_fake_attempt() {
    let rig = Rig::new(
        vec![rate()],
        vec![LlmRoute::new("p", "provider", "m").with_credential_pool(pool(&["A"]))],
        true,
        LlmFallbackPolicy {
            max_attempts_per_route: 1,
            ..policy()
        },
    );
    assert!(matches!(
        rig.driver.complete(request()).await,
        Err(LlmError::Provider(provider))
            if provider.kind == LlmFailureKind::RateLimited { retry_after_ms: None }
                && provider.status.is_none()
                && provider.body_excerpt.is_none()
                && provider.retry_after_ms.is_none()
    ));
    let before = rig.sink.events().len();
    let error = rig.driver.complete(request()).await.unwrap_err();
    assert!(matches!(
        error,
        LlmError::Provider(ref provider)
            if provider.kind == LlmFailureKind::RateLimited { retry_after_ms: Some(1_000) }
                && provider.retry_after_ms == Some(1_000)
                && provider.status.is_none()
                && provider.body_excerpt.as_deref() == Some("credential_cooldown_active")
    ));
    assert_eq!(rig.issued().len(), 1);
    assert_eq!(rig.sink.events().len(), before);
}

#[tokio::test(start_paused = true)]
async fn v045_stream_before_visible_event_shares_state_with_complete() {
    let rig = Rig::new(
        vec![rate(), Outcome::Pass, Outcome::Pass],
        routes(pool(&["A", "B"])),
        true,
        policy(),
    );
    let items = rig.driver.stream(request()).collect::<Vec<_>>().await;
    assert!(items.iter().all(Result::is_ok));
    rig.driver.complete(request()).await.unwrap();
    assert_eq!(rig.issued().len(), 3);
    assert_eq!(
        rig.issued()[2].1,
        Some(CredentialRef::Env { name: "B".into() })
    );
}

#[tokio::test(start_paused = true)]
async fn v045_stream_after_visible_event_records_without_replay() {
    for first in [
        LlmStreamEvent::MessageStart,
        LlmStreamEvent::TextDelta("x".into()),
        LlmStreamEvent::Usage(LlmUsage {
            input_tokens: Some(1),
            output_tokens: Some(0),
            total_tokens: Some(1),
            ..Default::default()
        }),
        LlmStreamEvent::ToolCallArgumentsDelta {
            id: "call-1".into(),
            delta: "{".into(),
        },
    ] {
        let rig = Rig::new(
            vec![
                Outcome::Partial {
                    first: first.clone(),
                    kind: LlmFailureKind::AuthRejected,
                },
                Outcome::Pass,
            ],
            routes(pool(&["A", "A", "B"])),
            true,
            policy(),
        );
        let mut output = rig.driver.stream(request());
        assert_eq!(output.next().await.unwrap().unwrap(), first);
        assert!(matches!(
            output.next().await,
            Some(Err(LlmError::Provider(provider))) if provider.kind == LlmFailureKind::AuthRejected
        ));
        assert!(output.next().await.is_none());
        assert_eq!(rig.issued().len(), 1);
        assert!(rig.sink.events().is_empty());
        rig.driver.complete(request()).await.unwrap();
        assert_eq!(
            rig.issued()[1].1,
            Some(CredentialRef::Env { name: "B".into() })
        );
        assert!(!rig.suppress.is_suppressed("p").await);
    }
}

#[tokio::test(start_paused = true)]
async fn v045_inflight_success_does_not_clear_newer_failure() {
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let rig = Rig::new(
        vec![
            Outcome::Wait {
                started: started.clone(),
                release: release.clone(),
            },
            rate(),
            Outcome::Pass,
            Outcome::Pass,
        ],
        routes(pool(&["A"])),
        true,
        LlmFallbackPolicy {
            max_attempts_per_route: 1,
            ..policy()
        },
    );
    let driver = rig.driver.clone();
    let first = tokio::spawn(async move { driver.complete(request()).await });
    started.notified().await;
    rig.driver.complete(request()).await.unwrap();
    release.notify_one();
    first.await.unwrap().unwrap();
    rig.driver.complete(request()).await.unwrap();
    let ids: Vec<_> = rig.issued().into_iter().map(|(id, _)| id).collect();
    assert_eq!(ids, ["p", "p", "q", "q"]);
}
#[tokio::test(start_paused = true)]
async fn v045_deadline_does_not_invent_credential_failure() {
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let rig = Rig::new(
        vec![
            Outcome::Wait {
                started: started.clone(),
                release,
            },
            Outcome::Pass,
        ],
        routes(pool(&["A"])),
        true,
        policy(),
    );
    let mut req = request();
    req.metadata.total_timeout_ms = Some(5);
    let driver = rig.driver.clone();
    let call = tokio::spawn(async move { driver.complete(req).await });
    started.notified().await;
    tokio::time::advance(Duration::from_millis(5)).await;
    assert!(matches!(
        call.await.unwrap(),
        Err(LlmError::DeadlineExceeded { timeout_ms: 5 })
    ));
    rig.driver.complete(request()).await.unwrap();
    assert_eq!(rig.issued().len(), 2);
    assert!(rig.issued().iter().all(|(id, _)| id == "p"));
    assert!(rig.sink.events().is_empty());
    assert!(!rig.suppress.is_suppressed("p").await);
}

#[tokio::test(start_paused = true)]
async fn v045_retry_after_remains_bounded_for_complete_and_stream() {
    let cases = [
        (None, None, true, 0_u128),
        (Some(10), Some(20), true, 20),
        (Some(20), Some(10), true, 20),
        (Some(0), Some(0), true, 0),
        (Some(100), None, true, 100),
        (Some(101), None, false, 0),
        (None, Some(u64::MAX), false, 0),
    ];
    for streaming in [false, true] {
        for (outer, inner, rotates, waited_ms) in cases {
            let rig = Rig::new(
                vec![
                    Outcome::Fail {
                        kind: LlmFailureKind::RateLimited {
                            retry_after_ms: inner,
                        },
                        hint: outer,
                        at_factory: false,
                    },
                    Outcome::Pass,
                    Outcome::Pass,
                ],
                routes(pool(&["A", "B"])),
                true,
                policy(),
            );
            let before = tokio::time::Instant::now();
            if streaming {
                assert!(rig
                    .driver
                    .stream(request())
                    .collect::<Vec<_>>()
                    .await
                    .iter()
                    .all(Result::is_ok));
            } else {
                rig.driver.complete(request()).await.unwrap();
            }
            assert_eq!(before.elapsed().as_millis(), waited_ms);
            assert_eq!(rig.issued()[1].0, if rotates { "p" } else { "q" });
            assert!(!rig.suppress.is_suppressed("p").await);
            rig.driver.complete(request()).await.unwrap();
            assert_eq!(
                rig.issued().last().unwrap().1,
                Some(CredentialRef::Env { name: "B".into() })
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn v045_deadline_during_backoff_preserves_observed_failure() {
    let rig = Rig::new(
        vec![rate(), Outcome::Pass],
        routes(pool(&["A", "B"])),
        true,
        LlmFallbackPolicy {
            base_backoff_ms: 20,
            ..policy()
        },
    );
    let mut req = request();
    req.metadata.total_timeout_ms = Some(5);
    assert!(matches!(
        rig.driver.complete(req).await,
        Err(LlmError::DeadlineExceeded { timeout_ms: 5 })
    ));
    rig.driver.complete(request()).await.unwrap();
    assert_eq!(rig.issued().len(), 2);
    assert_eq!(
        rig.issued()[1].1,
        Some(CredentialRef::Env { name: "B".into() })
    );
    assert!(!rig.suppress.is_suppressed("p").await);
}

#[tokio::test(start_paused = true)]
async fn v045_multiple_cold_routes_preserve_real_error_precedence() {
    let rig = Rig::new(
        vec![
            rate(),
            Outcome::Fail {
                kind: LlmFailureKind::AuthRejected,
                hint: None,
                at_factory: false,
            },
            Outcome::Fail {
                kind: LlmFailureKind::Transient,
                hint: None,
                at_factory: false,
            },
        ],
        vec![
            LlmRoute::new("p", "provider", "m").with_credential_pool(pool(&["A"])),
            LlmRoute::new("q", "fallback", "m").with_credential_pool(pool(&["B"])),
        ],
        true,
        LlmFallbackPolicy {
            max_attempts_per_route: 1,
            ..policy()
        },
    );
    assert!(matches!(
        rig.driver.complete(request()).await,
        Err(LlmError::Provider(provider)) if provider.kind == LlmFailureKind::AuthRejected
    ));
    assert_eq!(rig.issued().len(), 2);
    let events = rig.sink.events().len();
    assert!(matches!(
        rig.driver.complete(request()).await,
        Err(LlmError::Provider(provider))
            if provider.kind == LlmFailureKind::RateLimited { retry_after_ms: Some(1_000) }
                && provider.provider_id.as_deref() == Some("provider")
                && provider.status.is_none()
    ));
    assert_eq!(rig.issued().len(), 2);
    assert_eq!(rig.sink.events().len(), events);
    tokio::time::advance(Duration::from_millis(1_000)).await;
    assert!(matches!(
        rig.driver.complete(request()).await,
        Err(LlmError::Provider(provider))
            if provider.kind == LlmFailureKind::Transient
                && provider.retry_after_ms.is_none()
                && provider.body_excerpt.is_none()
    ));
    assert_eq!(rig.issued().len(), 3);
}

#[tokio::test(start_paused = true)]
async fn v045_cancellation_drop_and_message_end_do_not_cool_credentials() {
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let rig = Rig::new(
        vec![
            Outcome::Wait { started, release },
            Outcome::Pass,
            Outcome::Pass,
        ],
        routes(pool(&["A"])),
        true,
        policy(),
    );
    let mut cancelled = request();
    cancelled.metadata.cancellation = Some(LlmCancellation {
        reason: Some("test".into()),
    });
    assert!(matches!(
        rig.driver.complete(cancelled.clone()).await,
        Err(LlmError::Cancelled { .. })
    ));
    let cancelled_items = rig.driver.stream(cancelled).collect::<Vec<_>>().await;
    assert!(matches!(
        cancelled_items.as_slice(),
        [Err(LlmError::Cancelled { .. })]
    ));
    assert!(rig.issued().is_empty());
    let mut output = rig.driver.stream(request());
    let mut next = Box::pin(output.next());
    assert!(futures_util::poll!(next.as_mut()).is_pending());
    drop(next);
    drop(output);
    let mut success = request();
    success.metadata.total_timeout_ms = Some(100);
    let items = rig.driver.stream(success).collect::<Vec<_>>().await;
    assert!(matches!(
        items.as_slice(),
        [Ok(LlmStreamEvent::MessageEnd { .. })]
    ));
    rig.driver.complete(request()).await.unwrap();
    assert_eq!(rig.issued().len(), 3);
    assert!(rig.issued().iter().all(|(id, _)| id == "p"));
    assert!(rig.sink.events().is_empty());
}

#[tokio::test(start_paused = true)]
async fn v045_unidentified_credentials_preserve_legacy_suppression() {
    for credential_pool in [
        None,
        Some(pool(&[])),
        Some(CredentialPool::new(vec![CredentialRef::None])),
    ] {
        let mut primary = LlmRoute::new("p", "provider", "m");
        primary.credential_pool = credential_pool;
        let rig = Rig::new(
            vec![
                Outcome::Fail {
                    kind: LlmFailureKind::AuthRejected,
                    hint: None,
                    at_factory: false,
                },
                Outcome::Pass,
                Outcome::Pass,
            ],
            vec![primary, LlmRoute::new("q", "fallback", "m")],
            true,
            LlmFallbackPolicy {
                max_attempts_per_route: 1,
                ..policy()
            },
        );
        rig.driver.complete(request()).await.unwrap();
        rig.driver.complete(request()).await.unwrap();
        assert!(rig.suppress.is_suppressed("p").await);
        let ids: Vec<_> = rig.issued().into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, ["p", "q", "q"]);
    }
}
