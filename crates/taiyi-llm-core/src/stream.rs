use std::pin::Pin;

use futures_core::Stream;

use crate::{error::LlmError, request::LlmRequest, response::LlmResponse};

#[async_trait::async_trait]
pub trait LlmDriver: Send + Sync {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse, LlmError>;

    fn stream(
        &self,
        _req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>>;
}

#[derive(Debug, Clone, PartialEq)]
pub enum LlmStreamEvent {}
