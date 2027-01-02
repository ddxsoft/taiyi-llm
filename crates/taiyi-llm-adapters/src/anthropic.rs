use std::pin::Pin;

use futures_core::Stream;
use futures_util::{stream, StreamExt};
use taiyi_llm_core::{LlmError, LlmStreamEvent};

use crate::{
    http_common::{self, HttpEndpoint},
    media::{self, ImageInputPolicy},
    HttpTransportPolicy, SharedHttpClient,
};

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
    transport_policy: HttpTransportPolicy,
    image_policy: ImageInputPolicy,
    stream_idle_timeout_ms: Option<u64>,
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
        Self::new_with_transport_policy(config, HttpTransportPolicy::default())
    }

    pub fn new_with_transport_policy(
        config: AnthropicDriverConfig,
        transport_policy: HttpTransportPolicy,
    ) -> Self {
        Self::with_http_client(config, SharedHttpClient::default_client(), transport_policy)
    }

    /// Constructs a driver reusing a shared connection pool across calls and credential rotations.
    pub fn with_http_client(
        config: AnthropicDriverConfig,
        shared_client: SharedHttpClient,
        transport_policy: HttpTransportPolicy,
    ) -> Self {
        Self {
            config,
            client: shared_client.client().clone(),
            transport_policy,
            image_policy: ImageInputPolicy::default(),
            stream_idle_timeout_ms: None,
        }
    }

    /// Sets a per-chunk idle timeout for SSE streaming responses.
    pub fn with_stream_idle_timeout_ms(mut self, timeout_ms: u64) -> Result<Self, LlmError> {
        if timeout_ms == 0 {
            return Err(LlmError::unsupported(
                "stream_idle_timeout_ms must be greater than zero",
            ));
        }
        self.stream_idle_timeout_ms = Some(timeout_ms);
        Ok(self)
    }

    /// Overrides raw image payload byte limits for multimodal requests.
    pub fn with_image_input_policy(mut self, policy: ImageInputPolicy) -> Self {
        self.image_policy = policy;
        self
    }
}

#[async_trait::async_trait]
impl taiyi_llm_core::LlmDriver for AnthropicDriver {
    async fn complete(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Result<taiyi_llm_core::LlmResponse, taiyi_llm_core::LlmError> {
        validate_anthropic_request(&req)?;
        let timeout_ms = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!("{}/v1/messages", self.config.base_url.trim_end_matches('/'));
        let body = self.request_body(req)?;
        let mut request = self
            .client
            .post(url)
            .header("anthropic-version", &self.config.anthropic_version)
            .json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.header("x-api-key", api_key);
        }

        let (status, response_text) = http_common::send_complete(
            request,
            HttpEndpoint {
                provider_id: &self.config.provider_id,
                model: &self.config.model,
                response_excerpt_chars: self.config.response_excerpt_chars,
                transport_policy: self.transport_policy,
                timeout_ms,
                stream_idle_timeout_ms: None,
            },
        )
        .await?;

        let body: AnthropicMessageResponse =
            serde_json::from_str(&response_text).map_err(|err| {
                taiyi_llm_core::LlmError::provider_with_source(
                    taiyi_llm_core::LlmFailureKind::NonRetryable,
                    Some(self.config.provider_id.clone()),
                    Some(self.config.model.clone()),
                    Some(status),
                    Some(crate::error_classification::bounded_body_excerpt(
                        &response_text,
                        self.config.response_excerpt_chars,
                    )),
                    None,
                    crate::sse::safe_json_error(err),
                )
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
    fn request_body(&self, req: taiyi_llm_core::LlmRequest) -> Result<serde_json::Value, LlmError> {
        self.request_body_with_stream(req, false)
    }

    fn streaming_request_body(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Result<serde_json::Value, LlmError> {
        self.request_body_with_stream(req, true)
    }

    fn request_body_with_stream(
        &self,
        req: taiyi_llm_core::LlmRequest,
        stream: bool,
    ) -> Result<serde_json::Value, LlmError> {
        let mut total_image_bytes = 0usize;
        if let Some(system) = req.system.as_deref() {
            media::validate_no_images(system, "system prompt")?;
        }
        let messages = anthropic_messages(req.messages, self.image_policy, &mut total_image_bytes)?;

        let mut body = serde_json::json!({
            "model": self.config.model,
            "messages": messages,
            "max_tokens": req.max_tokens.unwrap_or(1024),
        });

        let object = body.as_object_mut().expect("request body is an object");
        if let Some(system) = req.system {
            object.insert(
                "system".to_string(),
                serde_json::Value::String(http_common::text_from_blocks(&system)),
            );
        }
        let has_tools = !req.tools.is_empty();
        if has_tools {
            object.insert(
                "tools".to_string(),
                serde_json::Value::Array(req.tools.into_iter().map(anthropic_tool).collect()),
            );
            if let Some(tool_choice) = req.tool_choice {
                object.insert(
                    "tool_choice".to_string(),
                    anthropic_tool_choice(tool_choice),
                );
            }
        }
        if let Some(temperature) = req.temperature {
            object.insert("temperature".to_string(), serde_json::json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            object.insert("top_p".to_string(), serde_json::json!(top_p));
        }
        if let Some(stop_sequences) = req.stop_sequences {
            if !stop_sequences.is_empty() {
                object.insert(
                    "stop_sequences".to_string(),
                    serde_json::json!(stop_sequences),
                );
            }
        }
        if stream {
            object.insert("stream".to_string(), serde_json::json!(true));
        }

        Ok(body)
    }

    async fn open_stream(
        self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        if let Err(err) = validate_anthropic_request(&req) {
            return Box::pin(stream::once(async move { Err(err) }));
        }
        let timeout_ms = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!("{}/v1/messages", self.config.base_url.trim_end_matches('/'));
        let body = match self.streaming_request_body(req) {
            Ok(body) => body,
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        };
        let mut request = self
            .client
            .post(url)
            .header("anthropic-version", &self.config.anthropic_version)
            .json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.header("x-api-key", api_key);
        }

        http_common::open_sse_stream(
            request,
            HttpEndpoint {
                provider_id: &self.config.provider_id,
                model: &self.config.model,
                response_excerpt_chars: self.config.response_excerpt_chars,
                transport_policy: self.transport_policy,
                timeout_ms,
                stream_idle_timeout_ms: self.stream_idle_timeout_ms,
            },
            AnthropicParser::default(),
        )
        .await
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

#[derive(Debug, Default, Clone, Copy, serde::Deserialize)]
struct AnthropicUsage {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    #[serde(default)]
    cache_read_input_tokens: Option<u32>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u32>,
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
        usage: Option<AnthropicUsage>,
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
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, serde::Deserialize)]
struct AnthropicStreamMessageDelta {
    stop_reason: Option<String>,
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
            usage: self.usage.as_ref().map(normalize_anthropic_usage),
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
    if req.seed.is_some() {
        return Err(LlmError::unsupported(
            "seed is not supported by the anthropic adapter",
        ));
    }
    match &req.response_format {
        None | Some(taiyi_llm_core::LlmResponseFormat::Text) => Ok(()),
        Some(taiyi_llm_core::LlmResponseFormat::JsonObject) => Err(LlmError::unsupported(
            "json_object response_format is not supported by the anthropic adapter",
        )),
        Some(taiyi_llm_core::LlmResponseFormat::JsonSchema { .. }) => Err(LlmError::unsupported(
            "json_schema response_format is not supported by the anthropic adapter",
        )),
    }
}

fn anthropic_messages(
    messages: Vec<taiyi_llm_core::LlmMessage>,
    image_policy: ImageInputPolicy,
    total_image_bytes: &mut usize,
) -> Result<Vec<serde_json::Value>, LlmError> {
    let mut output = Vec::with_capacity(messages.len());
    let mut pending_tool_results: Vec<serde_json::Value> = Vec::new();

    for message in messages {
        match message {
            taiyi_llm_core::LlmMessage::Tool {
                tool_call_id,
                content,
            } => {
                let tool_content = if media::has_images(&content) {
                    serde_json::Value::Array(anthropic_content_blocks(
                        content,
                        image_policy,
                        total_image_bytes,
                    )?)
                } else {
                    serde_json::Value::String(http_common::text_from_blocks(&content))
                };
                pending_tool_results.push(serde_json::json!({
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": tool_content,
                }));
            }
            other => {
                if !pending_tool_results.is_empty() {
                    output.push(serde_json::json!({
                        "role": "user",
                        "content": std::mem::take(&mut pending_tool_results),
                    }));
                }
                output.push(anthropic_message(other, image_policy, total_image_bytes)?);
            }
        }
    }

    if !pending_tool_results.is_empty() {
        output.push(serde_json::json!({
            "role": "user",
            "content": pending_tool_results,
        }));
    }

    Ok(output)
}

fn anthropic_message(
    message: taiyi_llm_core::LlmMessage,
    image_policy: ImageInputPolicy,
    total_image_bytes: &mut usize,
) -> Result<serde_json::Value, LlmError> {
    match message {
        taiyi_llm_core::LlmMessage::User { content } => Ok(serde_json::json!({
            "role": "user",
            "content": anthropic_content_blocks(content, image_policy, total_image_bytes)?,
        })),
        taiyi_llm_core::LlmMessage::Assistant {
            content,
            tool_calls,
        } => {
            if let Some(blocks) = content.as_deref() {
                media::validate_no_images(blocks, "assistant message")?;
            }
            let mut blocks = anthropic_content_blocks(
                content.unwrap_or_default(),
                image_policy,
                total_image_bytes,
            )?;
            blocks.extend(tool_calls.into_iter().map(anthropic_tool_use_block));
            Ok(serde_json::json!({
                "role": "assistant",
                "content": blocks,
            }))
        }
        taiyi_llm_core::LlmMessage::Tool { .. } => {
            unreachable!("tool messages are merged in anthropic_messages")
        }
    }
}

fn anthropic_content_blocks(
    blocks: Vec<taiyi_llm_core::LlmContentBlock>,
    image_policy: ImageInputPolicy,
    total_image_bytes: &mut usize,
) -> Result<Vec<serde_json::Value>, LlmError> {
    let mut output = Vec::with_capacity(blocks.len());
    for block in blocks {
        match block {
            taiyi_llm_core::LlmContentBlock::Text(text)
            | taiyi_llm_core::LlmContentBlock::Thinking(text) => {
                output.push(serde_json::json!({
                    "type": "text",
                    "text": text,
                }));
            }
            taiyi_llm_core::LlmContentBlock::Image { media_type, source } => {
                output.push(media::encode_anthropic_image(
                    &media_type,
                    &source,
                    image_policy,
                    total_image_bytes,
                )?);
            }
        }
    }
    Ok(output)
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

fn anthropic_tool_choice(choice: taiyi_llm_core::LlmToolChoice) -> serde_json::Value {
    match choice {
        taiyi_llm_core::LlmToolChoice::Auto => serde_json::json!({ "type": "auto" }),
        taiyi_llm_core::LlmToolChoice::None => serde_json::json!({ "type": "none" }),
        taiyi_llm_core::LlmToolChoice::Required => serde_json::json!({ "type": "any" }),
        taiyi_llm_core::LlmToolChoice::Tool { name } => serde_json::json!({
            "type": "tool",
            "name": name,
        }),
    }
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
    accumulated_usage: AnthropicUsage,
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
                    merge_anthropic_usage(&mut self.accumulated_usage, usage);
                    events.push(Ok(LlmStreamEvent::Usage(normalize_anthropic_usage(
                        &self.accumulated_usage,
                    ))));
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
                    merge_anthropic_usage(&mut self.accumulated_usage, usage);
                    events.push(Ok(LlmStreamEvent::Usage(normalize_anthropic_usage(
                        &self.accumulated_usage,
                    ))));
                }
                if let Some(stop_reason) = delta.stop_reason {
                    self.finish = Some(anthropic_finish_reason(stop_reason));
                }
            }
            AnthropicStreamEvent::MessageStop => {
                if !self.started {
                    return vec![Err(self.eof_error(cx))];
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
    fn on_eof(&mut self, cx: &crate::sse::Context) -> Vec<Result<LlmStreamEvent, LlmError>> {
        vec![Err(self.eof_error(cx))]
    }
}

impl AnthropicParser {
    fn eof_error(&self, cx: &crate::sse::Context) -> LlmError {
        cx.error(
            taiyi_llm_core::LlmFailureKind::Transient,
            "anthropic stream ended before message_stop",
        )
    }
}

fn merge_anthropic_usage(acc: &mut AnthropicUsage, delta: AnthropicUsage) {
    if let Some(input) = delta.input_tokens {
        acc.input_tokens = Some(input);
    }
    if let Some(output) = delta.output_tokens {
        acc.output_tokens = Some(output);
    }
    if let Some(cache_read) = delta.cache_read_input_tokens {
        acc.cache_read_input_tokens = Some(cache_read);
    }
    if let Some(cache_creation) = delta.cache_creation_input_tokens {
        acc.cache_creation_input_tokens = Some(cache_creation);
    }
}

fn normalize_anthropic_usage(usage: &AnthropicUsage) -> taiyi_llm_core::LlmUsage {
    let has_any_input = usage.input_tokens.is_some()
        || usage.cache_read_input_tokens.is_some()
        || usage.cache_creation_input_tokens.is_some();
    let input_tokens = has_any_input.then(|| {
        usage
            .input_tokens
            .unwrap_or(0)
            .saturating_add(usage.cache_read_input_tokens.unwrap_or(0))
            .saturating_add(usage.cache_creation_input_tokens.unwrap_or(0))
    });
    let total_tokens = match (input_tokens, usage.output_tokens) {
        (Some(input), Some(output)) => Some(input.saturating_add(output)),
        _ => None,
    };
    taiyi_llm_core::LlmUsage {
        input_tokens,
        output_tokens: usage.output_tokens,
        total_tokens,
        cached_input_tokens: usage.cache_read_input_tokens,
        cache_creation_input_tokens: usage.cache_creation_input_tokens,
        reasoning_tokens: None,
        source: Some(taiyi_llm_core::LlmUsageSource::ProviderReported),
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
