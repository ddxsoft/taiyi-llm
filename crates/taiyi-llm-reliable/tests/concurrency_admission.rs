use futures_util::{stream, Stream, StreamExt};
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
fn failure(kind: LlmFailureKind) -> LlmError {
    LlmError::provider(kind, None, None, None, None, None)
}
fn end() -> LlmStreamEvent {
    LlmStreamEvent::MessageEnd {
        finish_reason: None,
    }
}
fn assert_busy(error: LlmError) {
    assert!(matches!(
        error,
        LlmError::Provider(ref provider)
            if provider.kind == LlmFailureKind::ProviderOverloaded
                && provider.provider_id.is_none()
                && provider.model.is_none()
                && provider.status.is_none()
                && provider.retry_after_ms.is_none()
                && provider.source.is_none()
                && provider.body_excerpt.as_deref() == Some("concurrency_limit_reached")
    ));
}
#[derive(Clone, Default)]
struct Gate {
    release: Arc<tokio::sync::Notify>,
}
impl Gate {
    async fn wait(&self) {
        self.release.notified().await;
    }
}
#[derive(Clone)]
enum Reply {
    Ok,
    Error(LlmFailureKind),
    Wait(Gate),
}
#[derive(Clone)]
enum Step {
    Event(LlmStreamEvent),
    Error(LlmFailureKind),
    Wait(Gate),
}
#[derive(Clone)]
struct Plan {
    build_gate: Option<Gate>,
    factory_error: Option<LlmFailureKind>,
    reply: Reply,
    steps: Vec<Step>,
}
impl Plan {
    fn ok() -> Self {
        Self {
            build_gate: None,
            factory_error: None,
            reply: Reply::Ok,
            steps: vec![Step::Event(end())],
        }
    }
    fn wait(gate: Gate) -> Self {
        Self {
            reply: Reply::Wait(gate.clone()),
            steps: vec![Step::Wait(gate), Step::Event(end())],
            ..Self::ok()
        }
    }
    fn error(kind: LlmFailureKind) -> Self {
        Self {
            reply: Reply::Error(kind.clone()),
            steps: vec![Step::Error(kind)],
            ..Self::ok()
        }
    }
    fn events(steps: Vec<Step>) -> Self {
        Self {
            steps,
            ..Self::ok()
        }
    }
}
struct Live(Arc<AtomicUsize>);
impl Live {
    fn new(count: Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        Self(count)
    }
}
impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}
type Issued = Arc<Mutex<Vec<(String, Option<CredentialRef>)>>>;
#[derive(Clone)]
struct Factory {
    plans: Arc<Mutex<VecDeque<Plan>>>,
    issued: Issued,
    live: Arc<AtomicUsize>,
}
struct Driver {
    plan: Plan,
    live: Arc<AtomicUsize>,
}
#[async_trait::async_trait]
impl LlmDriverFactory for Factory {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        let _live = Live::new(self.live.clone());
        self.issued.lock().unwrap().push((
            route.route_id.clone(),
            route
                .credential_pool
                .as_ref()
                .and_then(CredentialPool::next_ref),
        ));
        let plan = self
            .plans
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected factory call");
        if let Some(gate) = &plan.build_gate {
            gate.wait().await;
        }
        if let Some(kind) = &plan.factory_error {
            return Err(failure(kind.clone()));
        }
        Ok(Arc::new(Driver {
            plan,
            live: self.live.clone(),
        }))
    }
}
#[async_trait::async_trait]
impl LlmDriver for Driver {
    async fn complete(&self, _: LlmRequest) -> Result<LlmResponse, LlmError> {
        let _live = Live::new(self.live.clone());
        match self.plan.reply.clone() {
            Reply::Ok => Ok(response()),
            Reply::Error(kind) => Err(failure(kind)),
            Reply::Wait(gate) => {
                gate.wait().await;
                Ok(response())
            }
        }
    }
    fn stream(
        &self,
        _: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>> {
        let state = (
            VecDeque::from(self.plan.steps.clone()),
            Live::new(self.live.clone()),
        );
        Box::pin(stream::unfold(state, |(mut steps, live)| async move {
            loop {
                match steps.pop_front() {
                    Some(Step::Wait(gate)) => gate.wait().await,
                    Some(Step::Event(event)) => return Some((Ok(event), (steps, live))),
                    Some(Step::Error(kind)) => return Some((Err(failure(kind)), (steps, live))),
                    None => return None,
                }
            }
        }))
    }
}
fn routes() -> Vec<LlmRoute> {
    vec![
        LlmRoute::new("p", "provider", "m").with_credential_pool(CredentialPool::new(
            ["A", "B"]
                .into_iter()
                .map(|name| CredentialRef::Env { name: name.into() })
                .collect(),
        )),
        LlmRoute::new("f", "fallback", "m"),
    ]
}
fn policy() -> LlmFallbackPolicy {
    LlmFallbackPolicy {
        base_backoff_ms: 0,
        max_backoff_ms: 100,
        ..Default::default()
    }
}
struct Rig {
    driver: Arc<ReliableLlmDriver<Factory>>,
    factory: Factory,
    sink: Arc<RecordingFallbackEventSink>,
    suppress: Arc<ProfileSuppressRegistry>,
}
impl Rig {
    fn new(plans: Vec<Plan>, limit: Option<usize>) -> Self {
        Self::configured(plans, limit, false, policy())
    }
    fn configured(
        plans: Vec<Plan>,
        limit: Option<usize>,
        cooldown: bool,
        policy: LlmFallbackPolicy,
    ) -> Self {
        let factory = Factory {
            plans: Arc::new(Mutex::new(plans.into())),
            issued: Default::default(),
            live: Default::default(),
        };
        let sink = Arc::new(RecordingFallbackEventSink::default());
        let suppress = Arc::new(ProfileSuppressRegistry::default());
        let mut builder = ReliableLlmDriverBuilder::new(factory.clone())
            .routes(routes())
            .policy(policy)
            .event_sink(sink.clone())
            .suppress_registry(suppress.clone());
        if let Some(limit) = limit {
            builder = builder.max_concurrent_requests(limit);
        }
        if cooldown {
            builder = builder.credential_cooldown(CredentialCooldownPolicy {
                rate_limit_cooldown_ms: 1_000,
                auth_rejected_cooldown_ms: 2_000,
            });
        }
        Self {
            driver: Arc::new(builder.build().unwrap()),
            factory,
            sink,
            suppress,
        }
    }
    fn calls(&self) -> usize {
        self.factory.issued.lock().unwrap().len()
    }
    fn live(&self) -> usize {
        self.factory.live.load(Ordering::SeqCst)
    }
}

#[tokio::test]
async fn v046_complete_limit_is_opt_in_and_rejects_without_side_effects() {
    for limit in [None, Some(1)] {
        let gate = Gate::default();
        let rig = Rig::new(
            vec![Plan::wait(gate.clone()), Plan::ok(), Plan::ok()],
            limit,
        );
        let mut held = Box::pin(rig.driver.complete(request()));
        assert!(futures_util::poll!(held.as_mut()).is_pending());
        let result = rig.driver.complete(request()).await;
        if limit.is_some() {
            assert_busy(result.unwrap_err());
            assert_eq!(rig.calls(), 1);
        } else {
            result.unwrap();
            assert_eq!(rig.calls(), 2);
        }
        assert!(rig.sink.events().is_empty());
        assert!(!rig.suppress.is_suppressed("p").await);
        gate.release.notify_one();
        held.await.unwrap();
        assert_eq!(rig.live(), 0);
        rig.driver.complete(request()).await.unwrap();
        if limit.is_some() {
            assert_eq!(
                rig.factory.issued.lock().unwrap()[1].1,
                Some(CredentialRef::Env { name: "B".into() })
            );
        }
    }
}

#[tokio::test]
async fn v046_factory_success_failure_and_drop_release_capacity() {
    for drop_call in [false, true] {
        let gate = Gate::default();
        let rig = Rig::new(
            vec![
                Plan {
                    build_gate: Some(gate.clone()),
                    ..Plan::ok()
                },
                Plan::ok(),
                Plan::ok(),
            ],
            Some(1),
        );
        let mut held = Box::pin(rig.driver.complete(request()));
        assert!(futures_util::poll!(held.as_mut()).is_pending());
        assert_busy(rig.driver.complete(request()).await.unwrap_err());
        assert_eq!(rig.calls(), 1);
        if drop_call {
            drop(held);
        } else {
            gate.release.notify_one();
            held.await.unwrap();
        }
        assert_eq!(rig.live(), 0);
        rig.driver.complete(request()).await.unwrap();
    }
    for factory in [false, true] {
        let bad = if factory {
            Plan {
                factory_error: Some(LlmFailureKind::UnsupportedFeature),
                ..Plan::ok()
            }
        } else {
            Plan::error(LlmFailureKind::InvalidRequest)
        };
        let rig = Rig::new(vec![bad, Plan::ok()], Some(1));
        assert!(rig.driver.complete(request()).await.is_err());
        assert_eq!(rig.live(), 0);
        rig.driver.complete(request()).await.unwrap();
    }
}

#[tokio::test]
async fn v046_stream_is_lazy_and_shares_complete_capacity() {
    let gate = Gate::default();
    let rig = Rig::new(vec![Plan::wait(gate), Plan::ok(), Plan::ok()], Some(1));
    let mut lazy = rig.driver.stream(request());
    assert_eq!(rig.calls(), 0);
    let mut held = Box::pin(rig.driver.complete(request()));
    assert!(futures_util::poll!(held.as_mut()).is_pending());
    assert_busy(lazy.next().await.unwrap().unwrap_err());
    assert!(lazy.next().await.is_none());
    drop(held);
    assert!(lazy.next().await.is_none()); // 失败的流不会因空位而复活。
    for visible in [false, true] {
        let mut steps = vec![Step::Wait(Gate::default())];
        if visible {
            steps.insert(0, Step::Event(LlmStreamEvent::MessageStart));
        }
        let rig = Rig::new(vec![Plan::events(steps), Plan::ok()], Some(1));
        let mut held_stream = rig.driver.stream(request());
        if visible {
            assert!(matches!(
                held_stream.next().await,
                Some(Ok(LlmStreamEvent::MessageStart))
            ));
        } else {
            let mut next = Box::pin(held_stream.next());
            assert!(futures_util::poll!(next.as_mut()).is_pending());
            drop(next); // 只丢弃 next future，不会丢弃其借用的 stream。
        }
        assert_busy(rig.driver.complete(request()).await.unwrap_err());
        assert_eq!(rig.calls(), 1);
        drop(held_stream);
        assert_eq!(rig.live(), 0);
        rig.driver.complete(request()).await.unwrap();
    }
}

#[tokio::test]
async fn v046_stream_terminal_result_releases_without_another_poll() {
    for terminal in 0..3 {
        let steps = match terminal {
            0 => vec![Step::Event(end()), Step::Wait(Gate::default())],
            1 => vec![
                Step::Event(LlmStreamEvent::MessageStart),
                Step::Error(LlmFailureKind::AuthRejected),
            ],
            _ => vec![Step::Event(LlmStreamEvent::MessageStart)], // 随后 EOF。
        };
        let rig = Rig::new(vec![Plan::events(steps), Plan::ok()], Some(1));
        let mut events = rig.driver.stream(request());
        if terminal != 0 {
            events.next().await.unwrap().unwrap();
        }
        match terminal {
            0 => assert!(matches!(
                events.next().await,
                Some(Ok(LlmStreamEvent::MessageEnd { .. }))
            )),
            1 => assert!(matches!(
                events.next().await,
                Some(Err(LlmError::Provider(provider))) if provider.kind == LlmFailureKind::AuthRejected
            )),
            _ => assert!(matches!(
                events.next().await,
                Some(Err(LlmError::Provider(provider))) if provider.kind == LlmFailureKind::Transient
            )),
        }
        assert_eq!(rig.live(), 0);
        rig.driver.complete(request()).await.unwrap(); // 仍保留 events 对象，容量已归还。
        assert!(events.next().await.is_none());
        assert!(rig.sink.events().is_empty()); // 可见事件后没有 retry / fallback。
    }
}

#[tokio::test(start_paused = true)]
async fn v046_deadline_validation_precedes_admission_and_deadline_releases() {
    let rig = Rig::new(vec![Plan::wait(Gate::default()), Plan::ok()], Some(1));
    let mut held = Box::pin(rig.driver.complete(request()));
    assert!(futures_util::poll!(held.as_mut()).is_pending());
    let mut bad = request();
    bad.metadata.total_timeout_ms = Some(0);
    assert!(matches!(
        rig.driver.complete(bad.clone()).await,
        Err(LlmError::Unsupported { .. })
    ));
    assert!(matches!(
        rig.driver.stream(bad.clone()).next().await,
        Some(Err(LlmError::Unsupported { .. }))
    ));
    bad.metadata.cancellation = Some(LlmCancellation { reason: None });
    assert!(matches!(
        rig.driver.complete(bad.clone()).await,
        Err(LlmError::Cancelled { .. })
    ));
    assert!(matches!(
        rig.driver.stream(bad).next().await,
        Some(Err(LlmError::Cancelled { .. }))
    ));
    assert_eq!(rig.calls(), 1);
    drop(held);
    rig.driver.complete(request()).await.unwrap();
    for mode in 0..3 {
        let mut plan = Plan::wait(Gate::default());
        if mode == 2 {
            plan.steps
                .insert(0, Step::Event(LlmStreamEvent::MessageStart));
        }
        let rig = Rig::new(vec![plan, Plan::ok()], Some(1));
        let mut req = request();
        req.metadata.total_timeout_ms = Some(5);
        if mode != 0 {
            let mut events = rig.driver.stream(req);
            if mode == 2 {
                events.next().await.unwrap().unwrap();
            }
            assert!(matches!(
                events.next().await,
                Some(Err(LlmError::DeadlineExceeded { timeout_ms: 5 }))
            ));
            assert_eq!(rig.live(), 0);
            rig.driver.complete(request()).await.unwrap();
            assert!(events.next().await.is_none());
        } else {
            assert!(matches!(
                rig.driver.complete(req).await,
                Err(LlmError::DeadlineExceeded { timeout_ms: 5 })
            ));
            assert_eq!(rig.live(), 0);
            rig.driver.complete(request()).await.unwrap();
        }
        assert!(rig.sink.events().is_empty());
        assert!(!rig.suppress.is_suppressed("p").await);
    }
}

#[tokio::test(start_paused = true)]
async fn v046_deadline_tie_releases_before_delivering_the_error() {
    for streaming in [false, true] {
        let gate = Gate::default();
        let rig = Rig::new(vec![Plan::wait(gate.clone()), Plan::ok()], Some(1));
        let mut req = request();
        req.metadata.total_timeout_ms = Some(5);
        if streaming {
            let mut events = rig.driver.stream(req);
            let mut next = Box::pin(events.next());
            assert!(futures_util::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(5)).await;
            gate.release.notify_one();
            assert!(matches!(
                next.await,
                Some(Err(LlmError::DeadlineExceeded { timeout_ms: 5 }))
            ));
            assert_eq!(rig.live(), 0);
            rig.driver.complete(request()).await.unwrap();
            assert!(events.next().await.is_none());
        } else {
            let mut next = Box::pin(rig.driver.complete(req));
            assert!(futures_util::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(5)).await;
            gate.release.notify_one();
            assert!(matches!(
                next.await,
                Err(LlmError::DeadlineExceeded { timeout_ms: 5 })
            ));
            assert_eq!(rig.live(), 0);
            rig.driver.complete(request()).await.unwrap();
        }
    }
}

async fn invoke(driver: &impl LlmDriver, streaming: bool) -> Result<(), LlmError> {
    if streaming {
        let mut events = driver.stream(request());
        while let Some(event) = events.next().await {
            event?;
        }
        Ok(())
    } else {
        driver.complete(request()).await.map(|_| ())
    }
}

#[tokio::test(start_paused = true)]
async fn v046_backoff_rotation_and_fallback_keep_the_original_permit() {
    for streaming in [false, true] {
        for (kind, attempts, cooldown) in [
            (LlmFailureKind::Transient, 2, false),
            (
                LlmFailureKind::RateLimited {
                    retry_after_ms: None,
                },
                2,
                true,
            ),
            (
                LlmFailureKind::RateLimited {
                    retry_after_ms: Some(20),
                },
                2,
                true,
            ),
            (LlmFailureKind::ContextOverflow, 1, false),
        ] {
            let gate = Gate::default();
            let rig = Rig::configured(
                vec![Plan::error(kind), Plan::wait(gate.clone()), Plan::ok()],
                Some(1),
                cooldown,
                LlmFallbackPolicy {
                    max_attempts_per_route: attempts,
                    base_backoff_ms: 20,
                    ..policy()
                },
            );
            let mut held = Box::pin(invoke(rig.driver.as_ref(), streaming));
            assert!(futures_util::poll!(held.as_mut()).is_pending());
            assert_busy(rig.driver.complete(request()).await.unwrap_err());
            tokio::time::advance(Duration::from_millis(20)).await;
            assert!(futures_util::poll!(held.as_mut()).is_pending());
            assert_eq!(rig.calls(), 2);
            let expected_route = if attempts == 1 { "f" } else { "p" };
            assert_eq!(rig.factory.issued.lock().unwrap()[1].0, expected_route);
            assert_busy(rig.driver.complete(request()).await.unwrap_err());
            gate.release.notify_one();
            held.await.unwrap();
            rig.driver.complete(request()).await.unwrap();
        }
    }
}

struct GateSink(Gate);
#[async_trait::async_trait]
impl LlmFallbackEventSink for GateSink {
    async fn record(&self, _: LlmFallbackEvent) -> Result<(), LlmError> {
        self.0.wait().await;
        Ok(())
    }
}

#[tokio::test]
async fn v046_sink_wait_holds_capacity_and_drop_releases() {
    for streaming in [false, true] {
        let rig = Rig::new(
            vec![Plan::error(LlmFailureKind::Transient), Plan::ok()],
            Some(1),
        );
        let driver = ReliableLlmDriverBuilder::new(rig.factory.clone())
            .routes(routes())
            .max_concurrent_requests(1)
            .event_sink(Arc::new(GateSink(Gate::default())))
            .build()
            .unwrap();
        let mut held = Box::pin(invoke(&driver, streaming));
        assert!(futures_util::poll!(held.as_mut()).is_pending());
        assert_busy(driver.complete(request()).await.unwrap_err());
        assert_eq!(rig.calls(), 1);
        drop(held);
        driver.complete(request()).await.unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn v046_observed_cooldown_survives_deadline_and_busy_is_not_a_failure() {
    let rig = Rig::configured(
        vec![
            Plan::error(LlmFailureKind::RateLimited {
                retry_after_ms: None,
            }),
            Plan::wait(Gate::default()),
            Plan::ok(),
        ],
        Some(1),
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
    assert_eq!(rig.calls(), 1);
    let mut next = Box::pin(rig.driver.complete(request()));
    assert!(futures_util::poll!(next.as_mut()).is_pending());
    assert_eq!(
        rig.factory.issued.lock().unwrap()[1].1,
        Some(CredentialRef::Env { name: "B".into() })
    );
    let count = rig.sink.events().len();
    assert_busy(rig.driver.complete(request()).await.unwrap_err());
    assert_eq!(rig.sink.events().len(), count);
    assert_eq!(rig.calls(), 2);
    assert!(!rig.suppress.is_suppressed("p").await);
    drop(next);
    rig.driver.complete(request()).await.unwrap();
    assert_eq!(
        rig.factory.issued.lock().unwrap()[2].1,
        Some(CredentialRef::Env { name: "B".into() })
    );
}

#[tokio::test]
async fn v046_capacity_n_and_independent_builds() {
    let rig = Rig::new(
        vec![
            Plan::wait(Gate::default()),
            Plan::wait(Gate::default()),
            Plan::ok(),
            Plan::ok(),
        ],
        Some(2),
    );
    let clone = rig.driver.clone();
    let mut a = Box::pin(rig.driver.complete(request()));
    let mut b = Box::pin(clone.complete(request()));
    assert!(futures_util::poll!(a.as_mut()).is_pending());
    assert!(futures_util::poll!(b.as_mut()).is_pending());
    assert_busy(rig.driver.complete(request()).await.unwrap_err());
    let other = ReliableLlmDriverBuilder::new(rig.factory.clone())
        .routes(routes())
        .max_concurrent_requests(1)
        .build()
        .unwrap();
    other.complete(request()).await.unwrap(); // 相同 factory / route / ref，不共享容量。
    drop(a);
    drop(b);
    rig.driver.complete(request()).await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn v046_visible_credential_failure_cools_and_releases_without_replay() {
    let rig = Rig::configured(
        vec![
            Plan::events(vec![
                Step::Event(LlmStreamEvent::MessageStart),
                Step::Error(LlmFailureKind::AuthRejected),
            ]),
            Plan::ok(),
        ],
        Some(1),
        true,
        policy(),
    );
    let mut events = rig.driver.stream(request());
    events.next().await.unwrap().unwrap();
    assert_busy(rig.driver.complete(request()).await.unwrap_err());
    assert!(matches!(
        events.next().await,
        Some(Err(LlmError::Provider(provider))) if provider.kind == LlmFailureKind::AuthRejected
    ));
    assert_eq!(rig.live(), 0);
    assert!(rig.sink.events().is_empty());
    rig.driver.complete(request()).await.unwrap();
    assert_eq!(rig.calls(), 2);
    assert_eq!(
        rig.factory.issued.lock().unwrap()[1].1,
        Some(CredentialRef::Env { name: "B".into() })
    );
    assert!(!rig.suppress.is_suppressed("p").await);
    assert!(events.next().await.is_none());
}
