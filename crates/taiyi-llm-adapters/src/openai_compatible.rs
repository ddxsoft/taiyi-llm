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
pub struct OpenAiCompatibleDriverConfig {
    pub provider_id: String,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_ms: u64,
    pub response_excerpt_chars: usize,
}

#[derive(Clone)]
pub struct OpenAiCompatibleDriver {
    config: OpenAiCompatibleDriverConfig,
    client: reqwest::Client,
    transport_policy: HttpTransportPolicy,
    image_policy: ImageInputPolicy,
    stream_idle_timeout_ms: Option<u64>,
    include_stream_usage: bool,
    provider_options: serde_json::Map<String, serde_json::Value>,
}

impl std::fmt::Debug for OpenAiCompatibleDriverConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiCompatibleDriverConfig")
            .field("provider_id", &self.provider_id)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("timeout_ms", &self.timeout_ms)
            .field("response_excerpt_chars", &self.response_excerpt_chars)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for OpenAiCompatibleDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.config.fmt(f)
    }
}

impl OpenAiCompatibleDriver {
    pub fn new(config: OpenAiCompatibleDriverConfig) -> Self {
        Self::new_with_transport_policy(config, HttpTransportPolicy::default())
    }

    pub fn new_with_transport_policy(
        config: OpenAiCompatibleDriverConfig,
        transport_policy: HttpTransportPolicy,
    ) -> Self {
        Self::with_http_client(config, SharedHttpClient::default_client(), transport_policy)
    }

    /// Constructs a driver reusing a shared connection pool across calls and credential rotations.
    pub fn with_http_client(
        config: OpenAiCompatibleDriverConfig,
        shared_client: SharedHttpClient,
        transport_policy: HttpTransportPolicy,
    ) -> Self {
        Self {
            config,
            client: shared_client.client().clone(),
            transport_policy,
            image_policy: ImageInputPolicy::default(),
            stream_idle_timeout_ms: None,
            include_stream_usage: true,
            provider_options: Default::default(),
        }
    }

    /// Sets a per-chunk idle timeout for SSE streaming responses.
    ///
    /// When enabled, `timeout_ms` / `timeout_override_ms` bounds only response header
    /// establishment while `timeout_ms` passed here bounds each inter-chunk wait.
    pub fn with_stream_idle_timeout_ms(mut self, timeout_ms: u64) -> Result<Self, LlmError> {
        if timeout_ms == 0 {
            return Err(LlmError::unsupported(
                "stream_idle_timeout_ms must be greater than zero",
            ));
        }
        self.stream_idle_timeout_ms = Some(timeout_ms);
        Ok(self)
    }

    /// Controls whether streaming requests send `stream_options: { include_usage: true }`.
    /// Defaults to `true`. Disable for compatible endpoints that reject `stream_options`.
    pub fn with_stream_include_usage(mut self, enabled: bool) -> Self {
        self.include_stream_usage = enabled;
        self
    }

    /// Overrides raw image payload byte limits for multimodal requests.
    pub fn with_image_input_policy(mut self, policy: ImageInputPolicy) -> Self {
        self.image_policy = policy;
        self
    }

    /// Optional provider extensions, validated separately from standard request fields.
    /// Supported keys are `thinking` (enabled/disabled) and `reasoning_effort`.
    /// Model, token budgets, messages and stream mode cannot be overridden.
    pub fn with_provider_options(
        mut self,
        options: serde_json::Map<String, serde_json::Value>,
    ) -> Result<Self, LlmError> {
        for (name, value) in &options {
            let valid = match name.as_str() {
                "thinking" => value.as_object().is_some_and(|object| {
                    object.len() == 1
                        && matches!(
                            object.get("type").and_then(|v| v.as_str()),
                            Some("enabled" | "disabled")
                        )
                }),
                "reasoning_effort" => matches!(
                    value.as_str(),
                    Some("none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max")
                ),
                _ => false,
            };
            if !valid {
                return Err(LlmError::unsupported(
                    "invalid or unsupported provider option",
                ));
            }
        }
        self.provider_options = options;
        Ok(self)
    }
}

#[async_trait::async_trait]
impl taiyi_llm_core::LlmDriver for OpenAiCompatibleDriver {
    async fn complete(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Result<taiyi_llm_core::LlmResponse, taiyi_llm_core::LlmError> {
        validate_openai_request(&req)?;
        let timeout_ms = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let body = self.request_body(req)?;
        let mut request = self.client.post(url).json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.bearer_auth(api_key);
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

        let body: OpenAiChatResponse = serde_json::from_str(&response_text).map_err(|err| {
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

impl OpenAiCompatibleDriver {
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
        let mut messages = Vec::new();
        let mut total_image_bytes = 0usize;

        if let Some(system) = req.system {
            media::validate_no_images(&system, "system prompt")?;
            messages.push(serde_json::json!({
                "role": "system",
                "content": http_common::text_from_blocks(&system),
            }));
        }

        for message in req.messages {
            messages.push(match message {
                taiyi_llm_core::LlmMessage::User { content } => {
                    if media::has_images(&content) {
                        let mut parts = Vec::with_capacity(content.len());
                        for block in &content {
                            match block {
                                taiyi_llm_core::LlmContentBlock::Text(text)
                                | taiyi_llm_core::LlmContentBlock::Thinking(text) => {
                                    parts.push(serde_json::json!({
                                        "type": "text",
                                        "text": text,
                                    }));
                                }
                                taiyi_llm_core::LlmContentBlock::Image { media_type, source } => {
                                    parts.push(media::encode_openai_image(
                                        media_type,
                                        source,
                                        self.image_policy,
                                        &mut total_image_bytes,
                                    )?);
                                }
                            }
                        }
                        serde_json::json!({
                            "role": "user",
                            "content": parts,
                        })
                    } else {
                        serde_json::json!({
                            "role": "user",
                            "content": http_common::text_from_blocks(&content),
                        })
                    }
                }
                taiyi_llm_core::LlmMessage::Assistant {
                    content,
                    tool_calls,
                } => {
                    if let Some(blocks) = content.as_deref() {
                        media::validate_no_images(blocks, "assistant message")?;
                    }
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    if let Some(blocks) = content.as_deref() {
                        for block in blocks {
                            match block {
                                taiyi_llm_core::LlmContentBlock::Text(text) => {
                                    text_parts.push(text.as_str());
                                }
                                taiyi_llm_core::LlmContentBlock::Thinking(thinking)
                                    if !thinking.is_empty() =>
                                {
                                    thinking_parts.push(thinking.as_str());
                                }
                                taiyi_llm_core::LlmContentBlock::Thinking(_)
                                | taiyi_llm_core::LlmContentBlock::Image { .. } => {}
                            }
                        }
                    }
                    let content = if text_parts.is_empty() {
                        serde_json::Value::Null
                    } else {
                        serde_json::Value::String(text_parts.join("\n"))
                    };
                    let mut msg = serde_json::json!({
                        "role": "assistant",
                        "content": content,
                    });
                    if !thinking_parts.is_empty() {
                        msg.as_object_mut()
                            .expect("assistant message is an object")
                            .insert(
                                "reasoning_content".to_string(),
                                serde_json::Value::String(thinking_parts.join("\n")),
                            );
                    }
                    if !tool_calls.is_empty() {
                        msg.as_object_mut()
                            .expect("assistant message is an object")
                            .insert(
                                "tool_calls".to_string(),
                                serde_json::Value::Array(
                                    tool_calls.into_iter().map(openai_tool_call).collect(),
                                ),
                            );
                    }
                    msg
                }
                taiyi_llm_core::LlmMessage::Tool {
                    tool_call_id,
                    content,
                } => {
                    media::validate_no_images(&content, "openai tool message")?;
                    serde_json::json!({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": http_common::text_from_blocks(&content),
                    })
                }
            });
        }

        let mut body = serde_json::json!({
            "model": self.config.model,
            "messages": messages,
        });

        let object = body.as_object_mut().expect("request body is an object");
        let has_tools = !req.tools.is_empty();
        if has_tools {
            object.insert(
                "tools".to_string(),
                serde_json::Value::Array(req.tools.into_iter().map(openai_tool).collect()),
            );
            if let Some(tool_choice) = req.tool_choice {
                object.insert("tool_choice".to_string(), openai_tool_choice(tool_choice));
            }
        }
        if let Some(temperature) = req.temperature {
            object.insert("temperature".to_string(), serde_json::json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            object.insert("top_p".to_string(), serde_json::json!(top_p));
        }
        if let Some(max_tokens) = req.max_tokens {
            object.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
        }
        if let Some(stop_sequences) = req.stop_sequences {
            if !stop_sequences.is_empty() {
                object.insert("stop".to_string(), serde_json::json!(stop_sequences));
            }
        }
        if let Some(seed) = req.seed {
            object.insert("seed".to_string(), serde_json::json!(seed));
        }
        match req.response_format {
            None | Some(taiyi_llm_core::LlmResponseFormat::Text) => {}
            Some(taiyi_llm_core::LlmResponseFormat::JsonObject) => {
                object.insert(
                    "response_format".to_string(),
                    serde_json::json!({ "type": "json_object" }),
                );
            }
            Some(taiyi_llm_core::LlmResponseFormat::JsonSchema {
                name,
                schema,
                strict,
            }) => {
                object.insert(
                    "response_format".to_string(),
                    serde_json::json!({
                        "type": "json_schema",
                        "json_schema": {
                            "name": name,
                            "schema": schema,
                            "strict": strict,
                        }
                    }),
                );
            }
        }
        if stream {
            object.insert("stream".to_string(), serde_json::json!(true));
            if self.include_stream_usage {
                object.insert(
                    "stream_options".to_string(),
                    serde_json::json!({ "include_usage": true }),
                );
            }
        }

        object.extend(self.provider_options.clone());
        Ok(body)
    }

    async fn open_stream(
        self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        if let Err(err) = validate_openai_request(&req) {
            return Box::pin(stream::once(async move { Err(err) }));
        }
        let timeout_ms = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let body = match self.streaming_request_body(req) {
            Ok(body) => body,
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        };
        let mut request = self.client.post(url).json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.bearer_auth(api_key);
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
            OpenAiParser::default(),
        )
        .await
    }
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiChatResponse {
    choices: Vec<OpenAiChoice>,
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiChoice {
    message: OpenAiAssistantMessage,
    finish_reason: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiAssistantMessage {
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiResponseToolCall>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiResponseToolCall {
    id: String,
    function: OpenAiResponseFunctionCall,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiResponseFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiPromptTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u32>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiCompletionTokensDetails {
    #[serde(default)]
    reasoning_tokens: Option<u32>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    total_tokens: Option<u32>,
    #[serde(default)]
    prompt_tokens_details: Option<OpenAiPromptTokensDetails>,
    #[serde(default)]
    completion_tokens_details: Option<OpenAiCompletionTokensDetails>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiStreamChunk {
    #[serde(default)]
    choices: Vec<OpenAiStreamChoice>,
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiStreamChoice {
    #[serde(default)]
    delta: OpenAiStreamDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Default, serde::Deserialize)]
struct OpenAiStreamDelta {
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiStreamToolCallDelta>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiStreamToolCallDelta {
    index: Option<usize>,
    id: Option<String>,
    function: Option<OpenAiStreamFunctionDelta>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiStreamFunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Default)]
struct OpenAiStreamToolState {
    ids_by_index: std::collections::BTreeMap<usize, String>,
    open_ids: std::collections::BTreeSet<String>,
}

impl OpenAiChatResponse {
    fn into_llm_response(
        self,
        provider_id: String,
        model: String,
        body_excerpt: String,
    ) -> Result<taiyi_llm_core::LlmResponse, LlmError> {
        let choice = self.choices.into_iter().next();
        let mut content = Vec::new();
        if let Some(choice) = choice.as_ref() {
            let thinking = choice
                .message
                .reasoning_content
                .as_ref()
                .filter(|text| !text.is_empty())
                .or_else(|| {
                    choice
                        .message
                        .reasoning
                        .as_ref()
                        .filter(|text| !text.is_empty())
                });
            if let Some(thinking) = thinking {
                content.push(taiyi_llm_core::LlmContentBlock::Thinking(thinking.clone()));
            }
            if let Some(text) = choice
                .message
                .content
                .as_ref()
                .filter(|text| !text.is_empty())
            {
                content.push(taiyi_llm_core::LlmContentBlock::Text(text.clone()));
            }
        }
        let tool_calls = choice
            .as_ref()
            .map(|choice| {
                choice
                    .message
                    .tool_calls
                    .iter()
                    .map(openai_response_tool_call)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()
            .map_err(|err| {
                crate::sse::Context {
                    provider: provider_id.clone(),
                    model,
                    excerpt: 0,
                }
                .schema("", err)
            })?
            .unwrap_or_default();
        let finish_reason = choice
            .and_then(|choice| choice.finish_reason)
            .map(openai_finish_reason);

        Ok(taiyi_llm_core::LlmResponse {
            message: taiyi_llm_core::LlmAssistantMessage {
                content,
                tool_calls,
            },
            usage: self.usage.map(openai_usage),
            finish_reason,
            raw_provider_response: Some(taiyi_llm_core::RawProviderResponse {
                provider_id,
                body_excerpt,
                json: None,
            }),
        })
    }
}

fn openai_response_tool_call(
    tool_call: &OpenAiResponseToolCall,
) -> Result<taiyi_llm_core::LlmToolCall, serde_json::Error> {
    let arguments_json = if tool_call.function.arguments.trim().is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_str(&tool_call.function.arguments)?
    };

    Ok(taiyi_llm_core::LlmToolCall {
        id: tool_call.id.clone(),
        name: tool_call.function.name.clone(),
        arguments_json,
    })
}

fn openai_tool_call(tool_call: taiyi_llm_core::LlmToolCall) -> serde_json::Value {
    serde_json::json!({
        "id": tool_call.id,
        "type": "function",
        "function": {
            "name": tool_call.name,
            "arguments": tool_call.arguments_json.to_string(),
        },
    })
}

fn openai_tool(tool: taiyi_llm_core::LlmTool) -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters.schema,
        },
    })
}

fn validate_openai_request(req: &taiyi_llm_core::LlmRequest) -> Result<(), LlmError> {
    crate::sse::validate_request(req)?;
    if let Some(seed) = req.seed {
        if seed > i64::MAX as u64 {
            return Err(LlmError::unsupported(
                "seed must be <= i64::MAX for openai-compatible endpoints",
            ));
        }
    }
    Ok(())
}

fn openai_tool_choice(choice: taiyi_llm_core::LlmToolChoice) -> serde_json::Value {
    match choice {
        taiyi_llm_core::LlmToolChoice::Auto => serde_json::json!("auto"),
        taiyi_llm_core::LlmToolChoice::None => serde_json::json!("none"),
        taiyi_llm_core::LlmToolChoice::Required => serde_json::json!("required"),
        taiyi_llm_core::LlmToolChoice::Tool { name } => serde_json::json!({
            "type": "function",
            "function": { "name": name },
        }),
    }
}

fn openai_usage(usage: OpenAiUsage) -> taiyi_llm_core::LlmUsage {
    taiyi_llm_core::LlmUsage {
        input_tokens: usage.prompt_tokens,
        output_tokens: usage.completion_tokens,
        total_tokens: usage.total_tokens,
        cached_input_tokens: usage
            .prompt_tokens_details
            .and_then(|details| details.cached_tokens),
        cache_creation_input_tokens: None,
        reasoning_tokens: usage
            .completion_tokens_details
            .and_then(|details| details.reasoning_tokens),
        source: Some(taiyi_llm_core::LlmUsageSource::ProviderReported),
    }
}

fn openai_finish_reason(reason: String) -> taiyi_llm_core::LlmFinishReason {
    match reason.as_str() {
        "stop" => taiyi_llm_core::LlmFinishReason::Stop,
        "length" => taiyi_llm_core::LlmFinishReason::Length,
        "tool_calls" => taiyi_llm_core::LlmFinishReason::ToolCalls,
        "content_filter" => taiyi_llm_core::LlmFinishReason::ContentFilter,
        _ => taiyi_llm_core::LlmFinishReason::Other(reason),
    }
}

#[derive(Default)]
struct OpenAiParser {
    started: bool,
    done: bool,
    saw_end: bool,
    pending_finish_reason: Option<taiyi_llm_core::LlmFinishReason>,
    tools: OpenAiStreamToolState,
}
impl crate::sse::Parser for OpenAiParser {
    fn record(
        &mut self,
        data: &str,
        cx: &crate::sse::Context,
    ) -> Vec<Result<LlmStreamEvent, LlmError>> {
        if data.trim() == "[DONE]" {
            self.done = true;
            if !self.saw_end {
                return vec![Err(self.eof_error(cx))];
            }
            let mut events = Vec::new();
            for id in std::mem::take(&mut self.tools.open_ids) {
                events.push(Ok(LlmStreamEvent::ToolCallEnd { id }));
            }
            events.push(Ok(LlmStreamEvent::MessageEnd {
                finish_reason: self.pending_finish_reason.take(),
            }));
            return events;
        }
        let chunk: OpenAiStreamChunk = match serde_json::from_str(data) {
            Ok(chunk) => chunk,
            Err(err) => return vec![Err(cx.schema(data, err))],
        };
        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            events.push(Ok(LlmStreamEvent::MessageStart));
        }
        if let Some(usage) = chunk.usage {
            events.push(Ok(LlmStreamEvent::Usage(openai_usage(usage))));
        }

        for choice in chunk.choices {
            let thinking = choice
                .delta
                .reasoning_content
                .filter(|content| !content.is_empty())
                .or_else(|| choice.delta.reasoning.filter(|content| !content.is_empty()));
            if let Some(thinking) = thinking {
                events.push(Ok(LlmStreamEvent::ThinkingDelta(thinking)));
            }
            if let Some(content) = choice.delta.content.filter(|content| !content.is_empty()) {
                events.push(Ok(LlmStreamEvent::TextDelta(content)));
            }
            for tool_delta in choice.delta.tool_calls {
                let index = tool_delta.index.unwrap_or(0);
                if let Some(id) = tool_delta.id.clone() {
                    self.tools.ids_by_index.insert(index, id);
                }
                let Some(id) = self.tools.ids_by_index.get(&index).cloned() else {
                    continue;
                };
                if let Some(function) = tool_delta.function {
                    if let Some(name) = function.name {
                        if self.tools.open_ids.insert(id.clone()) {
                            events.push(Ok(LlmStreamEvent::ToolCallStart {
                                id: id.clone(),
                                name,
                            }));
                        }
                    }
                    if let Some(arguments) =
                        function.arguments.filter(|arguments| !arguments.is_empty())
                    {
                        events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                            id,
                            delta: arguments,
                        }));
                    }
                }
            }
            if let Some(reason) = choice.finish_reason {
                for id in std::mem::take(&mut self.tools.open_ids) {
                    events.push(Ok(LlmStreamEvent::ToolCallEnd { id }));
                }
                self.saw_end = true;
                self.pending_finish_reason = Some(openai_finish_reason(reason));
            }
        }

        events
    }
    fn done(&self) -> bool {
        self.done
    }
    fn on_eof(&mut self, cx: &crate::sse::Context) -> Vec<Result<LlmStreamEvent, LlmError>> {
        vec![Err(self.eof_error(cx))]
    }
}

impl OpenAiParser {
    fn eof_error(&self, cx: &crate::sse::Context) -> LlmError {
        cx.error(
            taiyi_llm_core::LlmFailureKind::Transient,
            "openai-compatible stream ended before completion marker",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use taiyi_llm_core::{LlmContentBlock, LlmMessage, LlmRequest, LlmToolCall};

    fn test_driver() -> OpenAiCompatibleDriver {
        OpenAiCompatibleDriver::new(OpenAiCompatibleDriverConfig {
            provider_id: "deepseek".to_string(),
            base_url: "https://api.deepseek.com".to_string(),
            model: "deepseek-flash".to_string(),
            api_key: None,
            timeout_ms: 10_000,
            response_excerpt_chars: 256,
        })
    }

    #[test]
    fn assistant_thinking_blocks_serialize_to_reasoning_content_not_content() {
        let driver = test_driver();
        let req = LlmRequest {
            messages: vec![
                LlmMessage::User {
                    content: vec![LlmContentBlock::Text("search docs".to_string())],
                },
                LlmMessage::Assistant {
                    content: Some(vec![LlmContentBlock::Thinking(
                        "I should call web search.".to_string(),
                    )]),
                    tool_calls: vec![LlmToolCall {
                        id: "call_1".to_string(),
                        name: "native_web_search".to_string(),
                        arguments_json: serde_json::json!({"query": "tavily"}),
                    }],
                },
            ],
            ..Default::default()
        };

        let body = driver.request_body(req).expect("request body");
        let assistant = &body["messages"][1];
        assert_eq!(assistant["role"], "assistant");
        assert!(assistant["content"].is_null(), "content must remain null");
        assert_eq!(assistant["reasoning_content"], "I should call web search.");
        assert_eq!(assistant["tool_calls"][0]["id"], "call_1");
    }

    #[test]
    fn assistant_thinking_and_text_blocks_serialize_separately() {
        let driver = test_driver();
        let req = LlmRequest {
            messages: vec![LlmMessage::Assistant {
                content: Some(vec![
                    LlmContentBlock::Thinking("step 1".to_string()),
                    LlmContentBlock::Text("final answer".to_string()),
                ]),
                tool_calls: vec![],
            }],
            ..Default::default()
        };

        let body = driver.request_body(req).expect("request body");
        let assistant = &body["messages"][0];
        assert_eq!(assistant["reasoning_content"], "step 1");
        assert_eq!(assistant["content"], "final answer");
        assert!(assistant.get("tool_calls").is_none());
    }

    #[test]
    fn assistant_without_thinking_omits_reasoning_content() {
        let driver = test_driver();
        let req = LlmRequest {
            messages: vec![LlmMessage::Assistant {
                content: None,
                tool_calls: vec![LlmToolCall {
                    id: "call_1".to_string(),
                    name: "native_web_search".to_string(),
                    arguments_json: serde_json::json!({"query": "tavily"}),
                }],
            }],
            ..Default::default()
        };

        let body = driver.request_body(req).expect("request body");
        let assistant = &body["messages"][0];
        assert!(assistant.get("reasoning_content").is_none());
        assert!(assistant["content"].is_null());
    }
}
