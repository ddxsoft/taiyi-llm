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
    assert!(matches!(error, LlmError::Provider {
        kind: LlmFailureKind::ProviderOverloaded, provider_id: None, model: None,
        status: None, retry_after_ms: None, source: None, body_excerpt: Some(ref body),
    } if body == "concurrency_limit_reached"));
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
                Some(Err(LlmError::Provider {
                    kind: LlmFailureKind::AuthRejected,
                    ..
                }))
            )),
            _ => assert!(matches!(
                events.next().await,
                Some(Err(LlmError::Provider {
                    kind: LlmFailureKind::Transient,
                    ..
                }))
            )),
        }
        assert_eq!(rig.live(), 0);
        rig.driver.complete(request()).await.unwrap(); // 仍保留 events 对象，容量已归还。
        assert!(events.next().await.is_none());
        assert!(rig.sink.events().is_empty()); // 可见事件后没有 retry / fallback。
    }
}
