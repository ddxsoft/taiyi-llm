use futures_util::{stream, Stream};
use std::{
    collections::VecDeque,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
use taiyi_llm_core::*;
use taiyi_llm_reliable::*;
use tokio::time::Instant;

#[derive(Clone)]
enum Reply {
    Success,
    Failure(LlmFailureKind),
    Deadline,
}
#[derive(Clone)]
enum Step {
    Event(LlmStreamEvent),
    Failure(LlmFailureKind),
}
#[derive(Clone)]
struct Attempt {
    build_ms: u64,
    call_ms: u64,
    build_deadline: bool,
    reply: Reply,
    events: Vec<(u64, Step)>,
}
impl Attempt {
    fn ok(ms: u64) -> Self {
        Self {
            build_ms: 0,
            call_ms: ms,
            build_deadline: false,
            reply: Reply::Success,
            events: vec![
                (0, Step::Event(LlmStreamEvent::MessageStart)),
                (
                    ms,
                    Step::Event(LlmStreamEvent::MessageEnd {
                        finish_reason: None,
                    }),
                ),
            ],
        }
    }
    fn fail(ms: u64, kind: LlmFailureKind) -> Self {
        Self {
            reply: Reply::Failure(kind.clone()),
            events: vec![(ms, Step::Failure(kind))],
            ..Self::ok(ms)
        }
    }
}
struct Guard(Arc<AtomicUsize>);
impl Guard {
    fn new(live: Arc<AtomicUsize>) -> Self {
        live.fetch_add(1, Ordering::SeqCst);
        Self(live)
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}
async fn wait(ms: u64) {
    if ms > 0 {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
}
fn provider_error(kind: LlmFailureKind) -> LlmError {
    LlmError::provider(kind, None, None, None, None, None)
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
fn request(total_timeout_ms: Option<u64>) -> LlmRequest {
    LlmRequest {
        messages: vec![],
        system: None,
        tools: vec![],
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata {
            total_timeout_ms,
            timeout_override_ms: Some(2_000),
            ..Default::default()
        },
    }
}
type Calls = Arc<Mutex<Vec<(String, Option<CredentialRef>)>>>;
type Seen = Arc<Mutex<Vec<(Option<u64>, Option<u64>)>>>;
#[derive(Clone)]
struct ProbeFactory {
    plans: Arc<Mutex<VecDeque<Attempt>>>,
    calls: Calls,
    seen: Seen,
    live: Arc<AtomicUsize>,
}
struct ProbeDriver {
    plan: Attempt,
    seen: Seen,
    live: Arc<AtomicUsize>,
}
#[async_trait::async_trait]
impl LlmDriverFactory for ProbeFactory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        let credential = route
            .credential_pool
            .as_ref()
            .and_then(CredentialPool::next_ref);
        self.calls
            .lock()
            .unwrap()
            .push((route.route_id.clone(), credential));
        let plan = self
            .plans
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected extra attempt");
        let _guard = Guard::new(self.live.clone());
        wait(plan.build_ms).await;
        if plan.build_deadline {
            return Err(LlmError::deadline_exceeded(5));
        }
        Ok(Arc::new(ProbeDriver {
            plan,
            seen: self.seen.clone(),
            live: self.live.clone(),
        }))
    }
}
#[async_trait::async_trait]
impl LlmDriver for ProbeDriver {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse, LlmError> {
        self.seen.lock().unwrap().push((
            req.metadata.timeout_override_ms,
            req.metadata.total_timeout_ms,
        ));
        let _guard = Guard::new(self.live.clone());
        wait(self.plan.call_ms).await;
        match self.plan.reply.clone() {
            Reply::Success => Ok(response()),
            Reply::Failure(kind) => Err(provider_error(kind)),
            Reply::Deadline => Err(LlmError::deadline_exceeded(5)),
        }
    }
    fn stream(
        &self,
        req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        self.seen.lock().unwrap().push((
            req.metadata.timeout_override_ms,
            req.metadata.total_timeout_ms,
        ));
        let state = (
            VecDeque::from(self.plan.events.clone()),
            Guard::new(self.live.clone()),
        );
        Box::pin(stream::unfold(state, |(mut events, guard)| async move {
            let (ms, step) = events.pop_front()?;
            wait(ms).await;
            let item = match step {
                Step::Event(event) => Ok(event),
                Step::Failure(kind) => Err(provider_error(kind)),
            };
            Some((item, (events, guard)))
        }))
    }
}
struct Rig {
    factory: ProbeFactory,
    suppress: Arc<ProfileSuppressRegistry>,
    sink: Arc<RecordingFallbackEventSink>,
}
impl Rig {
    fn new(plans: Vec<Attempt>) -> Self {
        Self {
            factory: ProbeFactory {
                plans: Arc::new(Mutex::new(plans.into())),
                calls: Default::default(),
                seen: Default::default(),
                live: Default::default(),
            },
            suppress: Default::default(),
            sink: Default::default(),
        }
    }
    fn builder(&self, attempts: usize, backoff: u64) -> ReliableLlmDriverBuilder<ProbeFactory> {
        ReliableLlmDriverBuilder::new(self.factory.clone())
            .routes(vec![
                LlmRoute::new("p", "test", "model").with_credential_pool(CredentialPool::new(
                    vec![
                        CredentialRef::Env { name: "A".into() },
                        CredentialRef::Env { name: "B".into() },
                    ],
                )),
                LlmRoute::new("f", "test", "model"),
            ])
            .policy(LlmFallbackPolicy {
                max_attempts_per_route: attempts,
                base_backoff_ms: backoff,
                max_backoff_ms: 100,
                ..Default::default()
            })
            .suppress_registry(self.suppress.clone())
            .event_sink(self.sink.clone())
    }
    fn live(&self) -> usize {
        self.factory.live.load(Ordering::SeqCst)
    }
}

#[tokio::test(start_paused = true)]
async fn v044_complete_budget_covers_factory_attempts_backoff_fallback_rotation() {
    let cases = vec![
        (
            "factory",
            vec![Attempt {
                build_ms: 100,
                ..Attempt::ok(0)
            }],
            1,
            0,
            50,
            1,
        ),
        ("complete", vec![Attempt::ok(100)], 1, 0, 50, 1),
        (
            "retry",
            vec![
                Attempt::fail(20, LlmFailureKind::Transient),
                Attempt::ok(100),
            ],
            2,
            10,
            50,
            2,
        ),
        (
            "fallback",
            vec![
                Attempt::fail(30, LlmFailureKind::Transient),
                Attempt::ok(100),
            ],
            1,
            0,
            50,
            2,
        ),
        (
            "hint",
            vec![Attempt::fail(
                0,
                LlmFailureKind::RateLimited {
                    retry_after_ms: Some(80),
                },
            )],
            2,
            0,
            30,
            1,
        ),
        (
            "rotation",
            vec![
                Attempt {
                    build_ms: 10,
                    ..Attempt::fail(
                        10,
                        LlmFailureKind::RateLimited {
                            retry_after_ms: Some(20),
                        },
                    )
                },
                Attempt {
                    build_ms: 10,
                    ..Attempt::ok(100)
                },
            ],
            2,
            0,
            45,
            2,
        ),
    ];
    for (name, plans, attempts, backoff, budget, calls) in cases {
        let rig = Rig::new(plans);
        let driver = rig.builder(attempts, backoff).build().unwrap();
        let start = Instant::now();
        let error = driver.complete(request(Some(budget))).await.unwrap_err();
        assert!(
            matches!(error, LlmError::DeadlineExceeded { timeout_ms } if timeout_ms == budget),
            "{name}"
        );
        assert_eq!(start.elapsed(), Duration::from_millis(budget), "{name}");
        assert_eq!(rig.factory.calls.lock().unwrap().len(), calls, "{name}");
        assert_eq!(rig.live(), 0, "{name}");
        assert!(!rig.suppress.is_suppressed("f").await);
        assert_eq!(rig.suppress.is_suppressed("p").await, name == "fallback");
        assert!(rig
            .factory
            .seen
            .lock()
            .unwrap()
            .iter()
            .all(|value| *value == (Some(2_000), None)));
        if name == "rotation" {
            let log = rig.factory.calls.lock().unwrap();
            assert_eq!(log[0].1, Some(CredentialRef::Env { name: "A".into() }));
            assert_eq!(log[1].1, Some(CredentialRef::Env { name: "B".into() }));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn v044_complete_defaults_validation_and_exact_boundary() {
    for (budget, delay, expected) in [
        (None, 100, "success"),
        (Some(50), 20, "success"),
        (Some(50), 50, "deadline"),
        (Some(0), 100, "invalid"),
        (Some(u64::from(u32::MAX)), 0, "success"),
        (Some(u64::MAX), 100, "invalid"),
    ] {
        let rig = Rig::new(vec![Attempt::ok(delay)]);
        let driver = rig.builder(1, 0).build().unwrap();
        let start = Instant::now();
        let result = driver.complete(request(budget)).await;
        match expected {
            "success" => {
                assert!(result.is_ok());
                assert_eq!(start.elapsed(), Duration::from_millis(delay));
            }
            "deadline" => assert!(matches!(
                result,
                Err(LlmError::DeadlineExceeded { timeout_ms: 50 })
            )),
            "invalid" => {
                assert!(matches!(result, Err(LlmError::Unsupported { .. })));
                assert!(rig.factory.calls.lock().unwrap().is_empty());
            }
            _ => unreachable!(),
        }
        assert_eq!(rig.live(), 0);
    }
    let rig = Rig::new(vec![Attempt::ok(100)]);
    let driver = rig.builder(1, 0).build().unwrap();
    let mut req = request(Some(0));
    req.metadata.cancellation = Some(LlmCancellation { reason: None });
    assert!(matches!(
        driver.complete(req).await,
        Err(LlmError::Cancelled { .. })
    ));
    assert!(rig.factory.calls.lock().unwrap().is_empty());
    for at_factory in [true, false] {
        let rig = Rig::new(vec![Attempt {
            build_deadline: at_factory,
            reply: Reply::Deadline,
            ..Attempt::ok(0)
        }]);
        let driver = rig.builder(2, 0).build().unwrap();
        assert!(matches!(
            driver.complete(request(None)).await,
            Err(LlmError::DeadlineExceeded { timeout_ms: 5 })
        ));
        assert_eq!(rig.factory.calls.lock().unwrap().len(), 1);
        assert!(rig.sink.events().is_empty());
        assert!(!rig.suppress.is_suppressed("p").await);
    }
}

struct SlowSink(Arc<AtomicUsize>);
#[async_trait::async_trait]
impl LlmFallbackEventSink for SlowSink {
    async fn record(&self, _event: LlmFallbackEvent) -> Result<(), LlmError> {
        let _guard = Guard::new(self.0.clone());
        wait(100).await;
        Ok(())
    }
}
#[tokio::test(start_paused = true)]
async fn v044_complete_bounds_sink_and_drops_pending_execution() {
    let rig = Rig::new(vec![Attempt::fail(0, LlmFailureKind::Transient)]);
    let driver = rig
        .builder(2, 0)
        .event_sink(Arc::new(SlowSink(rig.factory.live.clone())))
        .build()
        .unwrap();
    let start = Instant::now();
    assert!(matches!(
        driver.complete(request(Some(30))).await,
        Err(LlmError::DeadlineExceeded { timeout_ms: 30 })
    ));
    assert_eq!(start.elapsed(), Duration::from_millis(30));
    assert_eq!(rig.live(), 0);
    assert_eq!(rig.factory.calls.lock().unwrap().len(), 1);
    assert!(!rig.suppress.is_suppressed("p").await);
    for plan in [
        Attempt {
            build_ms: 100,
            ..Attempt::ok(0)
        },
        Attempt::ok(100),
        Attempt::fail(
            0,
            LlmFailureKind::RateLimited {
                retry_after_ms: Some(80),
            },
        ),
    ] {
        let rig = Rig::new(vec![plan, Attempt::ok(0)]);
        let driver = rig.builder(2, 0).build().unwrap();
        let mut future = Box::pin(driver.complete(request(Some(50))));
        assert!(futures_util::poll!(future.as_mut()).is_pending());
        drop(future);
        assert_eq!(rig.live(), 0);
        tokio::time::advance(Duration::from_millis(200)).await;
        assert_eq!(rig.factory.calls.lock().unwrap().len(), 1);
    }
}
