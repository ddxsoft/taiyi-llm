//! Shared LLM provider runtime contracts for Taiyi projects.

pub mod error;
pub mod request;
pub mod response;
pub mod stream;
pub mod tool;

pub use error::{LlmError, LlmFailureKind, LlmProviderError};
pub use request::{
    LlmCancellation, LlmContentBlock, LlmImageSource, LlmMessage, LlmRequest, LlmRequestMetadata,
    LlmResponseFormat, LlmToolChoice,
};
pub use response::{
    LlmAssistantMessage, LlmFinishReason, LlmResponse, LlmUsage, LlmUsageSource,
    RawProviderResponse,
};
pub use stream::{LlmDriver, LlmStreamEvent};
pub use tool::{LlmTool, LlmToolCall, LlmToolParameterSchema};
