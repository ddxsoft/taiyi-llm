use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmError, LlmFailureKind, LlmRequest, LlmResponse,
    LlmToolCall,
};

#[derive(Debug, Clone)]
pub enum StaticDriverFixture {
    Response(LlmResponse),
    Error(LlmFailureKind),
}

#[derive(Debug, Clone)]
pub struct StaticDriver {
    fixture: StaticDriverFixture,
}

impl StaticDriver {
    pub fn from_response(response: LlmResponse) -> Self {
        Self {
            fixture: StaticDriverFixture::Response(response),
        }
    }

    pub fn from_text(text: impl Into<String>) -> Self {
        Self::from_response(LlmResponse {
            message: LlmAssistantMessage {
                content: vec![LlmContentBlock::Text(text.into())],
                tool_calls: Vec::new(),
            },
            usage: None,
            finish_reason: None,
            raw_provider_response: None,
        })
    }

    pub fn from_tool_call(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments_json: serde_json::Value,
    ) -> Self {
        Self::from_response(LlmResponse {
            message: LlmAssistantMessage {
                content: Vec::new(),
                tool_calls: vec![LlmToolCall {
                    id: id.into(),
                    name: name.into(),
                    arguments_json,
                }],
            },
            usage: None,
            finish_reason: None,
            raw_provider_response: None,
        })
    }

    pub fn from_error(kind: LlmFailureKind) -> Self {
        Self {
            fixture: StaticDriverFixture::Error(kind),
        }
    }
}

#[async_trait::async_trait]
impl taiyi_llm_core::LlmDriver for StaticDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        match &self.fixture {
            StaticDriverFixture::Response(response) => Ok(response.clone()),
            StaticDriverFixture::Error(kind) => Err(LlmError::provider(
                kind.clone(),
                Some("static".to_string()),
                None,
                None,
                None,
                retry_after_ms(kind),
            )),
        }
    }
}

fn retry_after_ms(kind: &LlmFailureKind) -> Option<u64> {
    match kind {
        LlmFailureKind::RateLimited { retry_after_ms } => *retry_after_ms,
        _ => None,
    }
}
