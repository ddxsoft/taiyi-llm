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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmUsageSource {
    ProviderReported,
    Estimated,
    Unknown,
}

/// Provider-neutral token usage breakdown.
///
/// Normalization contract:
/// - `input_tokens` represents **total** input tokens (including cached reads and cache writes).
///   Adapters whose upstream API reports non-cached input separately (e.g. Anthropic) normalize
///   `input_tokens` to `non_cached_input + cached_input_tokens + cache_creation_input_tokens`.
/// - `cached_input_tokens` and `cache_creation_input_tokens` are non-overlapping subsets of
///   `input_tokens`.
/// - `reasoning_tokens` is a subset of `output_tokens`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmUsage {
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<LlmUsageSource>,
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
