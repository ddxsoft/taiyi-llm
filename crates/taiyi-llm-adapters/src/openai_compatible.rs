use std::{pin::Pin, time::Duration};

use futures_core::Stream;
use futures_util::{stream, StreamExt};
use taiyi_llm_core::{LlmError, LlmStreamEvent};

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
    transport_policy: crate::HttpTransportPolicy,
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
        Self::new_with_transport_policy(config, crate::HttpTransportPolicy::default())
    }

    pub fn new_with_transport_policy(
        config: OpenAiCompatibleDriverConfig,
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
            provider_options: Default::default(),
        }
    }
}

#[async_trait::async_trait]
impl taiyi_llm_core::LlmDriver for OpenAiCompatibleDriver {
    async fn complete(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Result<taiyi_llm_core::LlmResponse, taiyi_llm_core::LlmError> {
        crate::sse::validate_request(&req)?;
        let timeout = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let body = self.request_body(req);
        let mut request = self.client.post(url).json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.bearer_auth(api_key);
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

        let body: OpenAiChatResponse = serde_json::from_str(&response_text).map_err(|err| {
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

impl OpenAiCompatibleDriver {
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
        let mut messages = Vec::new();

        if let Some(system) = req.system {
            messages.push(serde_json::json!({
                "role": "system",
                "content": text_from_blocks(&system),
            }));
        }

        for message in req.messages {
            messages.push(match message {
                taiyi_llm_core::LlmMessage::User { content } => serde_json::json!({
                    "role": "user",
                    "content": text_from_blocks(&content),
                }),
                taiyi_llm_core::LlmMessage::Assistant {
                    content,
                    tool_calls,
                } => {
                    let content = content
                        .as_ref()
                        .map(|content| serde_json::Value::String(text_from_blocks(content)))
                        .unwrap_or(serde_json::Value::Null);
                    serde_json::json!({
                        "role": "assistant",
                        "content": content,
                        "tool_calls": tool_calls.into_iter().map(openai_tool_call).collect::<Vec<_>>(),
                    })
                }
                taiyi_llm_core::LlmMessage::Tool {
                    tool_call_id,
                    content,
                } => serde_json::json!({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": text_from_blocks(&content),
                }),
            });
        }

        let mut body = serde_json::json!({
            "model": self.config.model,
            "messages": messages,
        });

        let object = body.as_object_mut().expect("request body is an object");
        if !req.tools.is_empty() {
            object.insert(
                "tools".to_string(),
                serde_json::Value::Array(req.tools.into_iter().map(openai_tool).collect()),
            );
        }
        if let Some(temperature) = req.temperature {
            object.insert("temperature".to_string(), serde_json::json!(temperature));
        }
        if let Some(max_tokens) = req.max_tokens {
            object.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
        }
        if matches!(
            req.response_format,
            Some(taiyi_llm_core::LlmResponseFormat::JsonObject)
        ) {
            object.insert(
                "response_format".to_string(),
                serde_json::json!({ "type": "json_object" }),
            );
        }
        if stream {
            object.insert("stream".to_string(), serde_json::json!(true));
            object.insert(
                "stream_options".to_string(),
                serde_json::json!({ "include_usage": true }),
            );
        }

        object.extend(self.provider_options.clone());
        body
    }

    async fn open_stream(
        self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        if let Err(err) = crate::sse::validate_request(&req) {
            return Box::pin(stream::once(async move { Err(err) }));
        }
        let timeout = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let body = self.streaming_request_body(req);
        let mut request = self.client.post(url).json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.bearer_auth(api_key);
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
                OpenAiParser::default(),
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
struct OpenAiUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    total_tokens: Option<u32>,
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
        let content = choice
            .as_ref()
            .and_then(|choice| choice.message.content.clone())
            .filter(|content| !content.is_empty())
            .map(taiyi_llm_core::LlmContentBlock::Text)
            .into_iter()
            .collect();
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
            usage: self.usage.map(|usage| taiyi_llm_core::LlmUsage {
                input_tokens: usage.prompt_tokens,
                output_tokens: usage.completion_tokens,
                total_tokens: usage.total_tokens,
            }),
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
                return vec![Err(self.eof(cx))];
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
            events.push(Ok(LlmStreamEvent::Usage(taiyi_llm_core::LlmUsage {
                input_tokens: usage.prompt_tokens,
                output_tokens: usage.completion_tokens,
                total_tokens: usage.total_tokens,
            })));
        }

        for choice in chunk.choices {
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
    fn eof(&self, cx: &crate::sse::Context) -> LlmError {
        cx.error(
            taiyi_llm_core::LlmFailureKind::Transient,
            "openai-compatible stream ended before completion marker",
        )
    }
}

fn retry_after_ms(kind: &taiyi_llm_core::LlmFailureKind) -> Option<u64> {
    match kind {
        taiyi_llm_core::LlmFailureKind::RateLimited { retry_after_ms } => *retry_after_ms,
        _ => None,
    }
}
