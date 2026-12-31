use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use futures_util::Stream;
use taiyi_llm_core::{LlmError, LlmFailureKind, LlmStreamEvent};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::deadline::EventStream;

/// Maximum permitted value for `ReliableLlmDriverBuilder::max_concurrent_requests`.
pub const MAX_CONCURRENT_REQUESTS: usize = Semaphore::MAX_PERMITS;

pub(crate) fn new_limiter(limit: Option<usize>) -> Result<Option<Arc<Semaphore>>, LlmError> {
    match limit {
        None => Ok(None),
        Some(n) if (1..=MAX_CONCURRENT_REQUESTS).contains(&n) => {
            Ok(Some(Arc::new(Semaphore::new(n))))
        }
        Some(_) => Err(LlmError::unsupported(
            "max_concurrent_requests must be in 1..=Semaphore::MAX_PERMITS",
        )),
    }
}

fn busy_error() -> LlmError {
    LlmError::provider(
        LlmFailureKind::ProviderOverloaded,
        None,
        None,
        None,
        Some("concurrency_limit_reached".into()),
        None,
    )
}

pub(crate) fn try_admit(
    limiter: Option<&Arc<Semaphore>>,
) -> Result<Option<OwnedSemaphorePermit>, LlmError> {
    limiter
        .map(|limiter| {
            limiter
                .clone()
                .try_acquire_owned()
                .map_err(|_| busy_error())
        })
        .transpose()
}

type Event = Result<LlmStreamEvent, LlmError>;

struct AdmissionStream {
    inner: Option<EventStream>, // 字段 drop 顺序先释放内层，再释放 permit。
    limiter: Arc<Semaphore>,
    permit: Option<OwnedSemaphorePermit>,
    started: bool,
    done: bool,
}
impl AdmissionStream {
    fn stop(&mut self, event: Option<Event>) -> Poll<Option<Event>> {
        self.done = true;
        self.inner.take();
        self.permit.take();
        Poll::Ready(event)
    }
}
impl Stream for AdmissionStream {
    type Item = Event;
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Event>> {
        let state = self.get_mut();
        if state.done {
            return Poll::Ready(None);
        }
        if !state.started {
            state.started = true;
            match try_admit(Some(&state.limiter)) {
                Ok(permit) => state.permit = permit,
                Err(error) => return state.stop(Some(Err(error))),
            }
        }
        let result = state
            .inner
            .as_mut()
            .expect("active inner")
            .as_mut()
            .poll_next(cx);
        match result {
            Poll::Ready(Some(Ok(event))) if matches!(event, LlmStreamEvent::MessageEnd { .. }) => {
                state.stop(Some(Ok(event)))
            }
            Poll::Ready(Some(Err(error))) => state.stop(Some(Err(error))),
            Poll::Ready(None) => state.stop(None),
            other => other,
        }
    }
}
pub(crate) fn stream_with_admission(
    inner: EventStream,
    limiter: Option<Arc<Semaphore>>,
) -> EventStream {
    match limiter {
        None => inner,
        Some(limiter) => Box::pin(AdmissionStream {
            inner: Some(inner),
            limiter,
            permit: None,
            started: false,
            done: false,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LlmRoute, ReliableLlmDriverBuilder};

    #[tokio::test]
    async fn v046_empty_inner_stream_releases_on_eof() {
        use futures_util::StreamExt;
        let limiter = new_limiter(Some(1)).unwrap().unwrap();
        let mut events = stream_with_admission(
            Box::pin(futures_util::stream::empty()),
            Some(limiter.clone()),
        );
        assert!(events.next().await.is_none());
        assert_eq!(limiter.available_permits(), 1);
        assert!(events.next().await.is_none());
    }

    #[test]
    fn v046_limits_are_explicit_validated_and_last_setting_wins() {
        assert!(new_limiter(None).unwrap().is_none());
        for n in [1, Semaphore::MAX_PERMITS] {
            assert!(new_limiter(Some(n)).unwrap().is_some());
        }
        for n in [0, Semaphore::MAX_PERMITS + 1, usize::MAX] {
            assert!(matches!(
                new_limiter(Some(n)),
                Err(LlmError::Unsupported { .. })
            ));
            assert!(matches!(
                ReliableLlmDriverBuilder::new(())
                    .routes(vec![LlmRoute::new("p", "p", "m")])
                    .max_concurrent_requests(n)
                    .build(),
                Err(LlmError::Unsupported { .. })
            ));
        }
        assert!(ReliableLlmDriverBuilder::new(())
            .routes(vec![LlmRoute::new("p", "p", "m")])
            .max_concurrent_requests(0)
            .max_concurrent_requests(1)
            .build()
            .is_ok());
        assert!(ReliableLlmDriverBuilder::new(())
            .routes(vec![LlmRoute::new("p", "p", "m")])
            .max_concurrent_requests(1)
            .max_concurrent_requests(0)
            .build()
            .is_err());
    }

    #[test]
    fn v046_permits_are_shared_released_and_builds_are_isolated() {
        let a = new_limiter(Some(1)).unwrap().unwrap();
        let clone = a.clone();
        let b = new_limiter(Some(1)).unwrap().unwrap();
        let held = try_admit(Some(&a)).unwrap();
        assert!(try_admit(Some(&clone)).is_err());
        let independent = try_admit(Some(&b)).unwrap();
        drop(independent);
        drop(held);
        assert!(try_admit(Some(&clone)).is_ok());
        assert!(try_admit(None).unwrap().is_none());
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn v046_parallel_try_admit_never_exceeds_capacity() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let limiter = new_limiter(Some(3)).unwrap().unwrap();
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..16 {
            let (limiter, active, peak) = (limiter.clone(), active.clone(), peak.clone());
            tasks.push(tokio::spawn(async move {
                for _ in 0..64 {
                    if let Ok(permit) = try_admit(Some(&limiter)) {
                        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(now, Ordering::SeqCst);
                        tokio::task::yield_now().await;
                        active.fetch_sub(1, Ordering::SeqCst);
                        drop(permit);
                    } else {
                        tokio::task::yield_now().await;
                    }
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        assert!((1..=3).contains(&peak.load(Ordering::SeqCst)));
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(limiter.available_permits(), 3);
    }
}
