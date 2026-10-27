use std::sync::Arc;
use taiyi_llm_core::{LlmError, LlmFailureKind};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub(crate) fn new_limiter(limit: Option<usize>) -> Result<Option<Arc<Semaphore>>, LlmError> {
    match limit {
        None => Ok(None),
        Some(n) if (1..=Semaphore::MAX_PERMITS).contains(&n) => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LlmRoute, ReliableLlmDriverBuilder};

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
}
