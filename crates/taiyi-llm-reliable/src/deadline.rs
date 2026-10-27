use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use futures_util::{future::poll_fn, Stream};
use taiyi_llm_core::{LlmError, LlmStreamEvent};
use tokio::time::{sleep_until, Instant, Sleep};

#[derive(Clone, Copy)]
struct RequestDeadline {
    at: Instant,
    timeout_ms: u64,
}
impl RequestDeadline {
    fn start(timeout_ms: u64) -> Result<Self, LlmError> {
        if !(1..=u64::from(u32::MAX)).contains(&timeout_ms) {
            return Err(LlmError::unsupported(
                "total_timeout_ms must be in 1..=4294967295",
            ));
        }
        let at = Instant::now()
            .checked_add(Duration::from_millis(timeout_ms))
            .ok_or_else(|| LlmError::unsupported("total_timeout_ms cannot be represented"))?;
        Ok(Self { at, timeout_ms })
    }
    fn expired(&self) -> bool {
        Instant::now() >= self.at
    }
    fn error(&self) -> LlmError {
        LlmError::deadline_exceeded(self.timeout_ms)
    }
}
pub(crate) async fn complete_with_deadline<T>(
    timeout_ms: Option<u64>,
    operation: impl Future<Output = Result<T, LlmError>>,
) -> Result<T, LlmError> {
    let Some(timeout_ms) = timeout_ms else {
        return operation.await;
    };
    let deadline = RequestDeadline::start(timeout_ms)?;
    let timer = sleep_until(deadline.at);
    tokio::pin!(timer, operation);
    poll_fn(|cx| {
        // A ready response must not win a tie with the request deadline.
        if deadline.expired() || timer.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(deadline.error()));
        }
        let result = operation.as_mut().poll(cx);
        if deadline.expired() {
            Poll::Ready(Err(deadline.error()))
        } else {
            result
        }
    })
    .await
}

type Event = Result<LlmStreamEvent, LlmError>;
pub(crate) type EventStream = Pin<Box<dyn Stream<Item = Event> + Send + 'static>>;
struct DeadlineStream {
    inner: Option<EventStream>,
    timeout_ms: u64,
    clock: Option<(RequestDeadline, Pin<Box<Sleep>>)>,
    done: bool,
}
impl DeadlineStream {
    fn stop(&mut self, event: Option<Event>) -> Poll<Option<Event>> {
        self.done = true;
        self.inner.take();
        self.clock.take();
        Poll::Ready(event)
    }
}
impl Stream for DeadlineStream {
    type Item = Event;
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Event>> {
        let state = self.get_mut();
        if state.done {
            return Poll::Ready(None);
        }
        if state.clock.is_none() {
            // Creating a stream does not start its budget; the first poll does.
            match RequestDeadline::start(state.timeout_ms) {
                Ok(deadline) => state.clock = Some((deadline, Box::pin(sleep_until(deadline.at)))),
                Err(error) => return state.stop(Some(Err(error))),
            }
        }
        let (deadline, timer) = state.clock.as_mut().expect("clock initialized");
        let deadline = *deadline;
        if deadline.expired() || timer.as_mut().poll(cx).is_ready() {
            return state.stop(Some(Err(deadline.error())));
        }
        let result = state
            .inner
            .as_mut()
            .expect("inner initialized")
            .as_mut()
            .poll_next(cx);
        if deadline.expired() {
            return state.stop(Some(Err(deadline.error())));
        }
        match result {
            Poll::Ready(Some(Ok(event))) if matches!(event, LlmStreamEvent::MessageEnd { .. }) => {
                // MessageEnd is terminal even if the upstream never yields EOF.
                state.stop(Some(Ok(event)))
            }
            Poll::Ready(Some(Err(error))) => state.stop(Some(Err(error))),
            Poll::Ready(None) => state.stop(None),
            other => other,
        }
    }
}
pub(crate) fn stream_with_deadline(inner: EventStream, timeout_ms: Option<u64>) -> EventStream {
    match timeout_ms {
        None => inner,
        Some(timeout_ms) => Box::pin(DeadlineStream {
            inner: Some(inner),
            timeout_ms,
            clock: None,
            done: false,
        }),
    }
}
