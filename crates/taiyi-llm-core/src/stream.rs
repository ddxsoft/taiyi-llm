use std::pin::Pin;

use futures_core::Stream;
use futures_util::stream;
use serde::{Deserialize, Serialize};

use crate::{
    error::LlmError,
    request::LlmRequest,
    response::{LlmFinishReason, LlmResponse, LlmUsage},
};

#[async_trait::async_trait]
pub trait LlmDriver: Send + Sync {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse, LlmError>;

    fn stream(
        &self,
        _req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        Box::pin(stream::once(async {
            Err(LlmError::unsupported(
                "streaming is not supported by this driver",
            ))
        }))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LlmStreamEvent {
    MessageStart,
    TextDelta(String),
    ThinkingDelta(String),
    ToolCallStart {
        id: String,
        name: String,
    },
    ToolCallArgumentsDelta {
        id: String,
        delta: String,
    },
    ToolCallEnd {
        id: String,
    },
    Usage(LlmUsage),
    MessageEnd {
        finish_reason: Option<LlmFinishReason>,
    },
}
