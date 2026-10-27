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
        Err(LlmError::Provider {
            kind: LlmFailureKind::RateLimited {
                retry_after_ms: None
            },
            status: None,
            body_excerpt: None,
            retry_after_ms: None,
            ..
        })
    ));
    let before = rig.sink.events().len();
    let error = rig.driver.complete(request()).await.unwrap_err();
    assert!(matches!(error, LlmError::Provider {
        kind: LlmFailureKind::RateLimited { retry_after_ms: Some(1_000) },
        retry_after_ms: Some(1_000), status: None, body_excerpt: Some(ref code), ..
    } if code == "credential_cooldown_active"));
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
            Some(Err(LlmError::Provider {
                kind: LlmFailureKind::AuthRejected,
                ..
            }))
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
