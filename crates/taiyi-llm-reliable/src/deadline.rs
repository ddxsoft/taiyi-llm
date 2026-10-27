use futures_util::future::poll_fn;
use std::{future::Future, task::Poll, time::Duration};
use taiyi_llm_core::LlmError;
use tokio::time::{sleep_until, Instant};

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
