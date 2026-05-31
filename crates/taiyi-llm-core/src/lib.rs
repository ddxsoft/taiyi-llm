//! Shared LLM provider runtime contracts for Taiyi projects.

pub mod error;
pub mod request;
pub mod response;
pub mod stream;
pub mod tool;

pub use error::{LlmError, LlmFailureKind};
pub use request::{
    LlmCancellation, LlmContentBlock, LlmImageSource, LlmMessage, LlmRequest, LlmRequestMetadata,
    LlmResponseFormat,
};
pub use response::{
    LlmAssistantMessage, LlmFinishReason, LlmResponse, LlmUsage, RawProviderResponse,
};
pub use stream::{LlmDriver, LlmStreamEvent};
pub use tool::{LlmTool, LlmToolCall, LlmToolParameterSchema};
