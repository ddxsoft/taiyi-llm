use std::{pin::Pin, time::Duration};

use futures_core::Stream;
use futures_util::{stream, StreamExt};
use taiyi_llm_core::{LlmError, LlmStreamEvent};

#[derive(Clone)]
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
    transport_policy: crate::HttpTransportPolicy,
}

impl std::fmt::Debug for AnthropicDriverConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicDriverConfig")
            .field("provider_id", &self.provider_id)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("anthropic_version", &self.anthropic_version)
            .field("timeout_ms", &self.timeout_ms)
            .field("response_excerpt_chars", &self.response_excerpt_chars)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for AnthropicDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.config.fmt(f)
    }
}

impl AnthropicDriver {
    pub fn new(config: AnthropicDriverConfig) -> Self {
        Self::new_with_transport_policy(config, crate::HttpTransportPolicy::default())
    }

    pub fn new_with_transport_policy(
        config: AnthropicDriverConfig,
        transport_policy: crate::HttpTransportPolicy,
    ) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .expect("reqwest client configuration should be valid");

        Self {
            config,
            client,
            transport_policy,
        }
    }
}

#[async_trait::async_trait]
impl taiyi_llm_core::LlmDriver for AnthropicDriver {
    async fn complete(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Result<taiyi_llm_core::LlmResponse, taiyi_llm_core::LlmError> {
        validate_anthropic_request(&req)?;
        let timeout = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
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
            .timeout(Duration::from_millis(timeout))
            .send()
            .await
            .map_err(|err| taiyi_llm_core::LlmError::Provider {
                kind: taiyi_llm_core::LlmFailureKind::Transient,
                provider_id: Some(self.config.provider_id.clone()),
                model: Some(self.config.model.clone()),
                status: None,
                body_excerpt: None,
                retry_after_ms: None,
                source: Some(Box::new(err.without_url())),
            })?;
        let status = response.status();
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let response_text = crate::transport::read_text(
            response,
            self.transport_policy,
            &self.config.provider_id,
            &self.config.model,
        )
        .await?;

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
                    source: Some(crate::sse::safe_json_error(err)),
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

    fn stream(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let driver = self.clone();
        Box::pin(stream::once(async move { driver.open_stream(req).await }).flatten())
    }
}

impl AnthropicDriver {
    fn request_body(&self, req: taiyi_llm_core::LlmRequest) -> serde_json::Value {
        self.request_body_with_stream(req, false)
    }

    fn streaming_request_body(&self, req: taiyi_llm_core::LlmRequest) -> serde_json::Value {
        self.request_body_with_stream(req, true)
    }

    fn request_body_with_stream(
        &self,
        req: taiyi_llm_core::LlmRequest,
        stream: bool,
    ) -> serde_json::Value {
        let messages = anthropic_messages(req.messages);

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
        if stream {
            object.insert("stream".to_string(), serde_json::json!(true));
        }

        body
    }

    async fn open_stream(
        self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        if let Err(err) = validate_anthropic_request(&req) {
            return Box::pin(stream::once(async move { Err(err) }));
        }
        let timeout = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!("{}/v1/messages", self.config.base_url.trim_end_matches('/'));
        let body = self.streaming_request_body(req);
        let mut request = self
            .client
            .post(url)
            .header("anthropic-version", &self.config.anthropic_version)
            .json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.header("x-api-key", api_key);
        }

        match request.timeout(Duration::from_millis(timeout)).send().await {
            Ok(response) => self.stream_from_response(response).await,
            Err(err) => Box::pin(stream::once(async move {
                Err(taiyi_llm_core::LlmError::Provider {
                    kind: taiyi_llm_core::LlmFailureKind::Transient,
                    provider_id: Some(self.config.provider_id),
                    model: Some(self.config.model),
                    status: None,
                    body_excerpt: None,
                    retry_after_ms: None,
                    source: Some(Box::new(err.without_url())),
                })
            })),
        }
    }

    async fn stream_from_response(
        self,
        response: reqwest::Response,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let status = response.status();
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        if status.is_success() {
            let cx = crate::sse::Context {
                provider: self.config.provider_id,
                model: self.config.model,
                excerpt: self.config.response_excerpt_chars,
            };
            return crate::sse::response_stream(
                response,
                AnthropicParser::default(),
                cx,
                self.transport_policy.max_response_bytes,
            );
        }
        let response_text = match crate::transport::read_text(
            response,
            self.transport_policy,
            &self.config.provider_id,
            &self.config.model,
        )
        .await
        {
            Ok(text) => text,
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        };

        if !status.is_success() {
            let kind = crate::error_classification::classify_provider_error(
                status.as_u16(),
                retry_after.as_deref(),
                &response_text,
            );
            let err = taiyi_llm_core::LlmError::provider(
                kind.clone(),
                Some(self.config.provider_id),
                Some(self.config.model),
                Some(status.as_u16()),
                Some(crate::error_classification::bounded_body_excerpt(
                    &response_text,
                    self.config.response_excerpt_chars,
                )),
                retry_after_ms(&kind),
            );
            return Box::pin(stream::once(async move { Err(err) }));
        }

        unreachable!("successful responses return the incremental stream above")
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
    #[serde(rename = "thinking")]
    Thinking { thinking: String },
    #[serde(rename = "redacted_thinking")]
    RedactedThinking {},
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

#[derive(Debug, serde::Deserialize)]
#[serde(tag = "type")]
enum AnthropicStreamEvent {
    #[serde(rename = "message_start")]
    MessageStart { message: AnthropicStreamMessage },
    #[serde(rename = "content_block_start")]
    ContentBlockStart {
        index: usize,
        content_block: AnthropicStreamContentBlock,
    },
    #[serde(rename = "content_block_delta")]
    ContentBlockDelta {
        index: usize,
        delta: AnthropicStreamContentDelta,
    },
    #[serde(rename = "content_block_stop")]
    ContentBlockStop { index: usize },
    #[serde(rename = "message_delta")]
    MessageDelta {
        delta: AnthropicStreamMessageDelta,
        usage: Option<AnthropicStreamUsage>,
    },
    #[serde(rename = "message_stop")]
    MessageStop,
    #[serde(rename = "error")]
    Error { error: AnthropicStreamError },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, serde::Deserialize)]
struct AnthropicStreamMessage {
    usage: Option<AnthropicStreamUsage>,
}

#[derive(Debug, serde::Deserialize)]
struct AnthropicStreamMessageDelta {
    stop_reason: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct AnthropicStreamUsage {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
}

#[derive(Debug, serde::Deserialize)]
struct AnthropicStreamError {
    #[serde(rename = "type")]
    error_type: Option<String>,
    message: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(tag = "type")]
enum AnthropicStreamContentBlock {
    #[serde(rename = "text")]
    Text {},
    #[serde(rename = "thinking")]
    Thinking {},
    #[serde(rename = "redacted_thinking")]
    RedactedThinking {},
    #[serde(rename = "tool_use")]
    ToolUse { id: String, name: String },
}

#[derive(Debug, serde::Deserialize)]
#[serde(tag = "type")]
enum AnthropicStreamContentDelta {
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: String },
    #[serde(rename = "signature_delta")]
    Signature {},
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: String },
}

#[derive(Debug, Default)]
struct AnthropicStreamToolState {
    ids_by_index: std::collections::BTreeMap<usize, String>,
    open_ids_by_index: std::collections::BTreeMap<usize, String>,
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
                AnthropicContentBlock::Thinking { thinking } => {
                    content.push(taiyi_llm_core::LlmContentBlock::Thinking(thinking));
                }
                AnthropicContentBlock::RedactedThinking {} => {}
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

fn validate_anthropic_request(req: &taiyi_llm_core::LlmRequest) -> Result<(), LlmError> {
    crate::sse::validate_request(req)?;
    if matches!(
        req.response_format,
        Some(taiyi_llm_core::LlmResponseFormat::JsonObject)
    ) {
        return Err(LlmError::unsupported(
            "json_object response_format is not supported by the anthropic adapter",
        ));
    }
    Ok(())
}

fn anthropic_messages(messages: Vec<taiyi_llm_core::LlmMessage>) -> Vec<serde_json::Value> {
    let mut output = Vec::with_capacity(messages.len());
    let mut pending_tool_results: Vec<serde_json::Value> = Vec::new();

    for message in messages {
        match message {
            taiyi_llm_core::LlmMessage::Tool {
                tool_call_id,
                content,
            } => {
                pending_tool_results.push(serde_json::json!({
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": text_from_blocks(&content),
                }));
            }
            other => {
                if !pending_tool_results.is_empty() {
                    output.push(serde_json::json!({
                        "role": "user",
                        "content": std::mem::take(&mut pending_tool_results),
                    }));
                }
                output.push(anthropic_message(other));
            }
        }
    }

    if !pending_tool_results.is_empty() {
        output.push(serde_json::json!({
            "role": "user",
            "content": pending_tool_results,
        }));
    }

    output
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

#[derive(Default)]
struct AnthropicParser {
    started: bool,
    stopped: bool,
    finish: Option<taiyi_llm_core::LlmFinishReason>,
    tools: AnthropicStreamToolState,
}
impl crate::sse::Parser for AnthropicParser {
    fn record(
        &mut self,
        data: &str,
        cx: &crate::sse::Context,
    ) -> Vec<Result<LlmStreamEvent, LlmError>> {
        let event: AnthropicStreamEvent = match serde_json::from_str(data) {
            Ok(event) => event,
            Err(err) => return vec![Err(cx.schema(data, err))],
        };
        let mut events = Vec::new();
        match event {
            AnthropicStreamEvent::MessageStart { message } => {
                self.started = true;
                events.push(Ok(LlmStreamEvent::MessageStart));
                if let Some(usage) = message.usage {
                    events.push(Ok(LlmStreamEvent::Usage(anthropic_stream_usage(usage))));
                }
            }
            AnthropicStreamEvent::ContentBlockStart {
                index,
                content_block: AnthropicStreamContentBlock::ToolUse { id, name, .. },
            } => {
                self.tools.ids_by_index.insert(index, id.clone());
                self.tools.open_ids_by_index.insert(index, id.clone());
                events.push(Ok(LlmStreamEvent::ToolCallStart { id, name }));
            }
            AnthropicStreamEvent::ContentBlockDelta {
                delta: AnthropicStreamContentDelta::Text { text },
                ..
            } if !text.is_empty() => events.push(Ok(LlmStreamEvent::TextDelta(text))),
            AnthropicStreamEvent::ContentBlockDelta {
                delta: AnthropicStreamContentDelta::Thinking { thinking },
                ..
            } if !thinking.is_empty() => events.push(Ok(LlmStreamEvent::ThinkingDelta(thinking))),
            AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicStreamContentDelta::InputJson { partial_json },
            } if !partial_json.is_empty() => {
                if let Some(id) = self.tools.ids_by_index.get(&index).cloned() {
                    events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                        id,
                        delta: partial_json,
                    }));
                }
            }
            AnthropicStreamEvent::ContentBlockStop { index } => {
                if let Some(id) = self.tools.open_ids_by_index.remove(&index) {
                    events.push(Ok(LlmStreamEvent::ToolCallEnd { id }));
                }
            }
            AnthropicStreamEvent::MessageDelta { delta, usage } => {
                if let Some(usage) = usage {
                    events.push(Ok(LlmStreamEvent::Usage(anthropic_stream_usage(usage))));
                }
                self.finish = delta.stop_reason.map(anthropic_finish_reason);
            }
            AnthropicStreamEvent::MessageStop => {
                if !self.started {
                    return vec![Err(self.eof(cx))];
                }
                self.stopped = true;
                events.push(Ok(LlmStreamEvent::MessageEnd {
                    finish_reason: self.finish.take(),
                }));
            }
            AnthropicStreamEvent::Error { error } => {
                let body_excerpt = error.message.unwrap_or_else(|| {
                    error
                        .error_type
                        .clone()
                        .unwrap_or_else(|| "anthropic stream error".to_string())
                });
                events.push(Err(taiyi_llm_core::LlmError::provider(
                    anthropic_stream_error_kind(error.error_type.as_deref()),
                    Some(cx.provider.clone()),
                    Some(cx.model.clone()),
                    None,
                    Some(crate::error_classification::bounded_body_excerpt(
                        &body_excerpt,
                        cx.excerpt,
                    )),
                    None,
                )));
                return events;
            }
            _ => {}
        }

        events
    }
    fn done(&self) -> bool {
        self.stopped
    }
    fn eof(&self, cx: &crate::sse::Context) -> LlmError {
        cx.error(
            taiyi_llm_core::LlmFailureKind::Transient,
            "anthropic stream ended before message_stop",
        )
    }
}

fn anthropic_stream_usage(usage: AnthropicStreamUsage) -> taiyi_llm_core::LlmUsage {
    let total_tokens = match (usage.input_tokens, usage.output_tokens) {
        (Some(input), Some(output)) => Some(input + output),
        _ => None,
    };
    taiyi_llm_core::LlmUsage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        total_tokens,
    }
}

fn anthropic_stream_error_kind(error_type: Option<&str>) -> taiyi_llm_core::LlmFailureKind {
    match error_type {
        Some("authentication_error") | Some("permission_error") => {
            taiyi_llm_core::LlmFailureKind::AuthRejected
        }
        Some("rate_limit_error") => taiyi_llm_core::LlmFailureKind::RateLimited {
            retry_after_ms: None,
        },
        Some("invalid_request_error") => taiyi_llm_core::LlmFailureKind::NonRetryable,
        Some("overloaded_error") => taiyi_llm_core::LlmFailureKind::ProviderOverloaded,
        Some("api_error") => taiyi_llm_core::LlmFailureKind::Transient,
        _ => taiyi_llm_core::LlmFailureKind::Transient,
    }
}

fn retry_after_ms(kind: &taiyi_llm_core::LlmFailureKind) -> Option<u64> {
    match kind {
        taiyi_llm_core::LlmFailureKind::RateLimited { retry_after_ms } => *retry_after_ms,
        _ => None,
    }
}
