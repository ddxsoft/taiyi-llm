use std::time::Duration;

#[derive(Debug, Clone)]
pub struct AnthropicDriverConfig {
    pub provider_id: String,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub anthropic_version: String,
    pub timeout_ms: u64,
    pub response_excerpt_chars: usize,
}

#[derive(Clone)]
pub struct AnthropicDriver {
    config: AnthropicDriverConfig,
    client: reqwest::Client,
}

impl std::fmt::Debug for AnthropicDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicDriver")
            .field("provider_id", &self.config.provider_id)
            .field("base_url", &self.config.base_url)
            .field("model", &self.config.model)
            .field(
                "api_key",
                &self.config.api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("anthropic_version", &self.config.anthropic_version)
            .field("timeout_ms", &self.config.timeout_ms)
            .field(
                "response_excerpt_chars",
                &self.config.response_excerpt_chars,
            )
            .finish_non_exhaustive()
    }
}

impl AnthropicDriver {
    pub fn new(config: AnthropicDriverConfig) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms))
            .build()
            .expect("reqwest client configuration should be valid");

        Self { config, client }
    }
}

#[async_trait::async_trait]
impl taiyi_llm_core::LlmDriver for AnthropicDriver {
    async fn complete(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Result<taiyi_llm_core::LlmResponse, taiyi_llm_core::LlmError> {
        let url = format!("{}/v1/messages", self.config.base_url.trim_end_matches('/'));
        let body = self.request_body(req);
        let mut request = self
            .client
            .post(url)
            .header("anthropic-version", &self.config.anthropic_version)
            .json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.header("x-api-key", api_key);
        }

        let response = request
            .send()
            .await
            .map_err(|err| taiyi_llm_core::LlmError::Provider {
                kind: taiyi_llm_core::LlmFailureKind::Transient,
                provider_id: Some(self.config.provider_id.clone()),
                model: Some(self.config.model.clone()),
                status: None,
                body_excerpt: None,
                retry_after_ms: None,
                source: Some(Box::new(err)),
            })?;
        let status = response.status();
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let response_text =
            response
                .text()
                .await
                .map_err(|err| taiyi_llm_core::LlmError::Provider {
                    kind: taiyi_llm_core::LlmFailureKind::Transient,
                    provider_id: Some(self.config.provider_id.clone()),
                    model: Some(self.config.model.clone()),
                    status: Some(status.as_u16()),
                    body_excerpt: None,
                    retry_after_ms: None,
                    source: Some(Box::new(err)),
                })?;

        if !status.is_success() {
            let kind = crate::error_classification::classify_provider_error(
                status.as_u16(),
                retry_after.as_deref(),
                &response_text,
            );
            return Err(taiyi_llm_core::LlmError::provider(
                kind.clone(),
                Some(self.config.provider_id.clone()),
                Some(self.config.model.clone()),
                Some(status.as_u16()),
                Some(crate::error_classification::bounded_body_excerpt(
                    &response_text,
                    self.config.response_excerpt_chars,
                )),
                retry_after_ms(&kind),
            ));
        }

        let body: AnthropicMessageResponse =
            serde_json::from_str(&response_text).map_err(|err| {
                taiyi_llm_core::LlmError::Provider {
                    kind: taiyi_llm_core::LlmFailureKind::NonRetryable,
                    provider_id: Some(self.config.provider_id.clone()),
                    model: Some(self.config.model.clone()),
                    status: Some(status.as_u16()),
                    body_excerpt: Some(crate::error_classification::bounded_body_excerpt(
                        &response_text,
                        self.config.response_excerpt_chars,
                    )),
                    retry_after_ms: None,
                    source: Some(Box::new(err)),
                }
            })?;

        body.into_llm_response(
            self.config.provider_id.clone(),
            self.config.model.clone(),
            crate::error_classification::bounded_body_excerpt(
                &response_text,
                self.config.response_excerpt_chars,
            ),
        )
    }
}

impl AnthropicDriver {
    fn request_body(&self, req: taiyi_llm_core::LlmRequest) -> serde_json::Value {
        let messages = req
            .messages
            .into_iter()
            .map(anthropic_message)
            .collect::<Vec<_>>();

        let mut body = serde_json::json!({
            "model": self.config.model,
            "messages": messages,
            "max_tokens": req.max_tokens.unwrap_or(1024),
        });

        let object = body.as_object_mut().expect("request body is an object");
        if let Some(system) = req.system {
            object.insert(
                "system".to_string(),
                serde_json::Value::String(text_from_blocks(&system)),
            );
        }
        if !req.tools.is_empty() {
            object.insert(
                "tools".to_string(),
                serde_json::Value::Array(req.tools.into_iter().map(anthropic_tool).collect()),
            );
        }
        if let Some(temperature) = req.temperature {
            object.insert("temperature".to_string(), serde_json::json!(temperature));
        }

        body
    }
}

#[derive(Debug, serde::Deserialize)]
struct AnthropicMessageResponse {
    content: Vec<AnthropicContentBlock>,
    stop_reason: Option<String>,
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(tag = "type")]
enum AnthropicContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
}

#[derive(Debug, serde::Deserialize)]
struct AnthropicUsage {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
}

impl AnthropicMessageResponse {
    fn into_llm_response(
        self,
        provider_id: String,
        model: String,
        body_excerpt: String,
    ) -> Result<taiyi_llm_core::LlmResponse, taiyi_llm_core::LlmError> {
        let mut content = Vec::new();
        let mut tool_calls = Vec::new();

        for block in self.content {
            match block {
                AnthropicContentBlock::Text { text } => {
                    content.push(taiyi_llm_core::LlmContentBlock::Text(text));
                }
                AnthropicContentBlock::ToolUse { id, name, input } => {
                    let arguments_json =
                        validate_tool_input(input, &provider_id, &model, &body_excerpt)?;
                    tool_calls.push(taiyi_llm_core::LlmToolCall {
                        id,
                        name,
                        arguments_json,
                    });
                }
            }
        }

        Ok(taiyi_llm_core::LlmResponse {
            message: taiyi_llm_core::LlmAssistantMessage {
                content,
                tool_calls,
            },
            usage: self.usage.map(|usage| {
                let total_tokens = match (usage.input_tokens, usage.output_tokens) {
                    (Some(input), Some(output)) => Some(input + output),
                    _ => None,
                };
                taiyi_llm_core::LlmUsage {
                    input_tokens: usage.input_tokens,
                    output_tokens: usage.output_tokens,
                    total_tokens,
                }
            }),
            finish_reason: self.stop_reason.map(anthropic_finish_reason),
            raw_provider_response: Some(taiyi_llm_core::RawProviderResponse {
                provider_id,
                body_excerpt,
                json: None,
            }),
        })
    }
}

fn validate_tool_input(
    input: serde_json::Value,
    provider_id: &str,
    model: &str,
    body_excerpt: &str,
) -> Result<serde_json::Value, taiyi_llm_core::LlmError> {
    if input.is_object() {
        return Ok(input);
    }

    Err(taiyi_llm_core::LlmError::provider(
        taiyi_llm_core::LlmFailureKind::NonRetryable,
        Some(provider_id.to_string()),
        Some(model.to_string()),
        Some(200),
        Some(body_excerpt.to_string()),
        None,
    ))
}

fn anthropic_message(message: taiyi_llm_core::LlmMessage) -> serde_json::Value {
    match message {
        taiyi_llm_core::LlmMessage::User { content } => serde_json::json!({
            "role": "user",
            "content": anthropic_content_blocks(content),
        }),
        taiyi_llm_core::LlmMessage::Assistant {
            content,
            tool_calls,
        } => {
            let mut blocks = content
                .unwrap_or_default()
                .into_iter()
                .filter_map(anthropic_content_block)
                .collect::<Vec<_>>();
            blocks.extend(tool_calls.into_iter().map(anthropic_tool_use_block));
            serde_json::json!({
                "role": "assistant",
                "content": blocks,
            })
        }
        taiyi_llm_core::LlmMessage::Tool {
            tool_call_id,
            content,
        } => serde_json::json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": tool_call_id,
                "content": text_from_blocks(&content),
            }],
        }),
    }
}

fn anthropic_content_blocks(
    blocks: Vec<taiyi_llm_core::LlmContentBlock>,
) -> Vec<serde_json::Value> {
    blocks
        .into_iter()
        .filter_map(anthropic_content_block)
        .collect()
}

fn anthropic_content_block(block: taiyi_llm_core::LlmContentBlock) -> Option<serde_json::Value> {
    match block {
        taiyi_llm_core::LlmContentBlock::Text(text)
        | taiyi_llm_core::LlmContentBlock::Thinking(text) => Some(serde_json::json!({
            "type": "text",
            "text": text,
        })),
        taiyi_llm_core::LlmContentBlock::Image { .. } => None,
    }
}

fn anthropic_tool_use_block(tool_call: taiyi_llm_core::LlmToolCall) -> serde_json::Value {
    serde_json::json!({
        "type": "tool_use",
        "id": tool_call.id,
        "name": tool_call.name,
        "input": tool_call.arguments_json,
    })
}

fn anthropic_tool(tool: taiyi_llm_core::LlmTool) -> serde_json::Value {
    serde_json::json!({
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters.schema,
    })
}

fn text_from_blocks(blocks: &[taiyi_llm_core::LlmContentBlock]) -> String {
    blocks
        .iter()
        .filter_map(|block| match block {
            taiyi_llm_core::LlmContentBlock::Text(text)
            | taiyi_llm_core::LlmContentBlock::Thinking(text) => Some(text.as_str()),
            taiyi_llm_core::LlmContentBlock::Image { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn anthropic_finish_reason(reason: String) -> taiyi_llm_core::LlmFinishReason {
    match reason.as_str() {
        "end_turn" | "stop_sequence" => taiyi_llm_core::LlmFinishReason::Stop,
        "max_tokens" => taiyi_llm_core::LlmFinishReason::Length,
        "tool_use" => taiyi_llm_core::LlmFinishReason::ToolCalls,
        _ => taiyi_llm_core::LlmFinishReason::Other(reason),
    }
}

fn retry_after_ms(kind: &taiyi_llm_core::LlmFailureKind) -> Option<u64> {
    match kind {
        taiyi_llm_core::LlmFailureKind::RateLimited { retry_after_ms } => *retry_after_ms,
        _ => None,
    }
}
