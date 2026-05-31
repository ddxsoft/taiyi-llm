use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmResponse {
    pub message: LlmAssistantMessage,
    pub usage: Option<LlmUsage>,
    pub finish_reason: Option<LlmFinishReason>,
    pub raw_provider_response: Option<RawProviderResponse>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmAssistantMessage {
    pub content: Vec<crate::request::LlmContentBlock>,
    pub tool_calls: Vec<crate::tool::LlmToolCall>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmUsage {
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmFinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawProviderResponse {
    pub provider_id: String,
    pub body_excerpt: String,
    pub json: Option<serde_json::Value>,
}
