use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::tool::LlmTool;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmRequest {
    pub messages: Vec<LlmMessage>,
    pub system: Option<Vec<LlmContentBlock>>,
    pub tools: Vec<LlmTool>,
    pub response_format: Option<LlmResponseFormat>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub metadata: LlmRequestMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmMessage {
    User {
        content: Vec<LlmContentBlock>,
    },
    Assistant {
        content: Option<Vec<LlmContentBlock>>,
        tool_calls: Vec<crate::tool::LlmToolCall>,
    },
    Tool {
        tool_call_id: String,
        content: Vec<LlmContentBlock>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmContentBlock {
    Text(String),
    Thinking(String),
    Image {
        media_type: String,
        source: LlmImageSource,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmImageSource {
    Bytes(bytes::Bytes),
    Url(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmResponseFormat {
    Text,
    JsonObject,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct LlmRequestMetadata {
    pub request_id: Option<String>,
    pub route_id: Option<String>,
    pub timeout_override_ms: Option<u64>,
    /// Total wall-clock budget for one ReliableLlmDriver execution.
    /// Starts at first poll; raw adapters do not enforce this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_timeout_ms: Option<u64>,
    pub cancellation: Option<LlmCancellation>,
    pub tags: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmCancellation {
    pub reason: Option<String>,
}
