use std::{
    collections::{BTreeMap, BTreeSet},
    pin::Pin,
};

use futures_core::Stream;
use futures_util::{stream, StreamExt};
use taiyi_llm_core::{LlmError, LlmFailureKind, LlmFinishReason, LlmStreamEvent};

use crate::{
    error_classification::{bounded_body_excerpt, classify_provider_error},
    http_common::{self, HttpEndpoint},
    media::{self, ImageInputPolicy},
    HttpTransportPolicy, SharedHttpClient,
};

const MAX_PROMPT_CACHE_KEY_LEN: usize = 128;

#[derive(Clone)]
pub struct OpenAiResponsesDriverConfig {
    pub provider_id: String,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_ms: u64,
    pub response_excerpt_chars: usize,
}

#[derive(Clone)]
pub struct OpenAiResponsesDriver {
    config: OpenAiResponsesDriverConfig,
    client: reqwest::Client,
    transport_policy: HttpTransportPolicy,
    image_policy: ImageInputPolicy,
    stream_idle_timeout_ms: Option<u64>,
    store: Option<bool>,
    provider_options: serde_json::Map<String, serde_json::Value>,
}

impl std::fmt::Debug for OpenAiResponsesDriverConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiResponsesDriverConfig")
            .field("provider_id", &self.provider_id)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("timeout_ms", &self.timeout_ms)
            .field("response_excerpt_chars", &self.response_excerpt_chars)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for OpenAiResponsesDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.config.fmt(f)
    }
}

impl OpenAiResponsesDriver {
    pub fn new(config: OpenAiResponsesDriverConfig) -> Self {
        Self::new_with_transport_policy(config, HttpTransportPolicy::default())
    }

    pub fn new_with_transport_policy(
        config: OpenAiResponsesDriverConfig,
        transport_policy: HttpTransportPolicy,
    ) -> Self {
        Self::with_http_client(config, SharedHttpClient::default_client(), transport_policy)
    }

    /// Constructs a driver reusing a shared connection pool across calls and credential rotations.
    pub fn with_http_client(
        config: OpenAiResponsesDriverConfig,
        shared_client: SharedHttpClient,
        transport_policy: HttpTransportPolicy,
    ) -> Self {
        Self {
            config,
            client: shared_client.client().clone(),
            transport_policy,
            image_policy: ImageInputPolicy::default(),
            stream_idle_timeout_ms: None,
            store: Some(false),
            provider_options: Default::default(),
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

    /// Controls the top-level `store` flag sent to the OpenAI Responses API.
    ///
    /// Defaults to `Some(false)` to keep calls stateless and avoid implicit server-side storage.
    /// Pass `None` to omit the field and defer to the upstream default.
    pub fn with_store(mut self, store: Option<bool>) -> Self {
        self.store = store;
        self
    }

    /// Optional provider extensions, validated separately from standard request fields.
    ///
    /// Supported keys:
    /// - `reasoning`: object with optional `effort` (`none|minimal|low|medium|high|xhigh`) and/or
    ///   `summary` (`auto|concise|detailed`)
    /// - `truncation`: `auto|disabled`
    /// - `service_tier`: `auto|default|flex|priority`
    /// - `verbosity`: `low|medium|high` (merged into `text.verbosity`)
    /// - `prompt_cache_key`: non-empty bounded ASCII identifier (`<= 128` chars)
    /// - `max_tool_calls`: positive integer (`>= 1`)
    pub fn with_provider_options(
        mut self,
        options: serde_json::Map<String, serde_json::Value>,
    ) -> Result<Self, LlmError> {
        for (name, value) in &options {
            let valid = match name.as_str() {
                "reasoning" => validate_reasoning_option(value),
                "truncation" => matches!(value.as_str(), Some("auto" | "disabled")),
                "service_tier" => {
                    matches!(
                        value.as_str(),
                        Some("auto" | "default" | "flex" | "priority")
                    )
                }
                "verbosity" => matches!(value.as_str(), Some("low" | "medium" | "high")),
                "prompt_cache_key" => value.as_str().is_some_and(is_valid_prompt_cache_key),
                "max_tool_calls" => value.as_u64().is_some_and(|n| n >= 1),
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

fn validate_reasoning_option(value: &serde_json::Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    if object.is_empty() {
        return false;
    }
    object.iter().all(|(k, v)| match k.as_str() {
        "effort" => matches!(
            v.as_str(),
            Some("none" | "minimal" | "low" | "medium" | "high" | "xhigh")
        ),
        "summary" => matches!(v.as_str(), Some("auto" | "concise" | "detailed")),
        _ => false,
    })
}

fn is_valid_prompt_cache_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_PROMPT_CACHE_KEY_LEN
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
}

#[async_trait::async_trait]
impl taiyi_llm_core::LlmDriver for OpenAiResponsesDriver {
    async fn complete(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Result<taiyi_llm_core::LlmResponse, LlmError> {
        validate_openai_responses_request(&req)?;
        let timeout_ms = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!("{}/responses", self.config.base_url.trim_end_matches('/'));
        let body = self.request_body_with_stream(req, false)?;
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

        let parsed: OpenAiResponsesResponse =
            serde_json::from_str(&response_text).map_err(|err| {
                LlmError::provider_with_source(
                    LlmFailureKind::NonRetryable,
                    Some(self.config.provider_id.clone()),
                    Some(self.config.model.clone()),
                    Some(status),
                    Some(bounded_body_excerpt(
                        &response_text,
                        self.config.response_excerpt_chars,
                    )),
                    None,
                    crate::sse::safe_json_error(err),
                )
            })?;

        parsed.into_llm_response(
            self.config.provider_id.clone(),
            self.config.model.clone(),
            bounded_body_excerpt(&response_text, self.config.response_excerpt_chars),
            self.config.response_excerpt_chars,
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

impl OpenAiResponsesDriver {
    fn request_body_with_stream(
        &self,
        req: taiyi_llm_core::LlmRequest,
        stream: bool,
    ) -> Result<serde_json::Value, LlmError> {
        let mut input = Vec::new();
        let mut total_image_bytes = 0usize;

        let instructions = if let Some(system) = req.system {
            media::validate_no_images(&system, "system prompt")?;
            let text = http_common::text_from_blocks(&system);
            (!text.is_empty()).then_some(text)
        } else {
            None
        };

        for message in req.messages {
            match message {
                taiyi_llm_core::LlmMessage::User { content } => {
                    let mut parts = Vec::with_capacity(content.len());
                    for block in &content {
                        match block {
                            taiyi_llm_core::LlmContentBlock::Text(text)
                            | taiyi_llm_core::LlmContentBlock::Thinking(text) => {
                                parts.push(serde_json::json!({
                                    "type": "input_text",
                                    "text": text,
                                }));
                            }
                            taiyi_llm_core::LlmContentBlock::Image { media_type, source } => {
                                parts.push(media::encode_openai_responses_image(
                                    media_type,
                                    source,
                                    self.image_policy,
                                    &mut total_image_bytes,
                                )?);
                            }
                        }
                    }
                    input.push(serde_json::json!({
                        "type": "message",
                        "role": "user",
                        "content": parts,
                    }));
                }
                taiyi_llm_core::LlmMessage::Assistant {
                    content,
                    tool_calls,
                } => {
                    if let Some(blocks) = content.as_deref() {
                        media::validate_no_images(blocks, "assistant message")?;
                        let text_parts: Vec<_> = blocks
                            .iter()
                            .filter_map(|block| match block {
                                taiyi_llm_core::LlmContentBlock::Text(text) => {
                                    Some(serde_json::json!({
                                        "type": "output_text",
                                        "text": text,
                                    }))
                                }
                                taiyi_llm_core::LlmContentBlock::Thinking(_)
                                | taiyi_llm_core::LlmContentBlock::Image { .. } => None,
                            })
                            .collect();
                        if !text_parts.is_empty() {
                            input.push(serde_json::json!({
                                "type": "message",
                                "role": "assistant",
                                "content": text_parts,
                            }));
                        }
                    }
                    for tool_call in tool_calls {
                        input.push(serde_json::json!({
                            "type": "function_call",
                            "call_id": tool_call.id,
                            "name": tool_call.name,
                            "arguments": tool_call.arguments_json.to_string(),
                        }));
                    }
                }
                taiyi_llm_core::LlmMessage::Tool {
                    tool_call_id,
                    content,
                } => {
                    media::validate_no_images(&content, "openai responses tool message")?;
                    input.push(serde_json::json!({
                        "type": "function_call_output",
                        "call_id": tool_call_id,
                        "output": http_common::text_from_blocks(&content),
                    }));
                }
            }
        }

        let mut body = serde_json::json!({
            "model": self.config.model,
            "input": input,
        });
        let object = body.as_object_mut().expect("request body is an object");

        if let Some(instructions) = instructions {
            object.insert(
                "instructions".to_string(),
                serde_json::Value::String(instructions),
            );
        }
        if let Some(store) = self.store {
            object.insert("store".to_string(), serde_json::json!(store));
        }

        if !req.tools.is_empty() {
            object.insert(
                "tools".to_string(),
                serde_json::Value::Array(req.tools.into_iter().map(responses_tool).collect()),
            );
            if let Some(tool_choice) = req.tool_choice {
                object.insert(
                    "tool_choice".to_string(),
                    responses_tool_choice(tool_choice),
                );
            }
        }
        if let Some(temperature) = req.temperature {
            object.insert("temperature".to_string(), serde_json::json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            object.insert("top_p".to_string(), serde_json::json!(top_p));
        }
        if let Some(max_tokens) = req.max_tokens {
            object.insert(
                "max_output_tokens".to_string(),
                serde_json::json!(max_tokens),
            );
        }

        let mut text_obj = serde_json::Map::new();
        match req.response_format {
            None | Some(taiyi_llm_core::LlmResponseFormat::Text) => {}
            Some(taiyi_llm_core::LlmResponseFormat::JsonObject) => {
                text_obj.insert(
                    "format".to_string(),
                    serde_json::json!({ "type": "json_object" }),
                );
            }
            Some(taiyi_llm_core::LlmResponseFormat::JsonSchema {
                name,
                schema,
                strict,
            }) => {
                text_obj.insert(
                    "format".to_string(),
                    serde_json::json!({
                        "type": "json_schema",
                        "name": name,
                        "schema": schema,
                        "strict": strict,
                    }),
                );
            }
        }
        if let Some(verbosity) = self.provider_options.get("verbosity") {
            text_obj.insert("verbosity".to_string(), verbosity.clone());
        }
        if !text_obj.is_empty() {
            object.insert("text".to_string(), serde_json::Value::Object(text_obj));
        }

        for (key, value) in &self.provider_options {
            if key != "verbosity" {
                object.insert(key.clone(), value.clone());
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
        if let Err(err) = validate_openai_responses_request(&req) {
            return Box::pin(stream::once(async move { Err(err) }));
        }
        let timeout_ms = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!("{}/responses", self.config.base_url.trim_end_matches('/'));
        let body = match self.request_body_with_stream(req, true) {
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
            OpenAiResponsesParser::default(),
        )
        .await
    }
}

fn validate_openai_responses_request(req: &taiyi_llm_core::LlmRequest) -> Result<(), LlmError> {
    crate::sse::validate_request(req)?;
    if req
        .stop_sequences
        .as_ref()
        .is_some_and(|stops| !stops.is_empty())
    {
        return Err(LlmError::unsupported(
            "stop_sequences is not supported by the openai responses adapter",
        ));
    }
    if req.seed.is_some() {
        return Err(LlmError::unsupported(
            "seed is not supported by the openai responses adapter",
        ));
    }
    Ok(())
}

fn responses_tool(tool: taiyi_llm_core::LlmTool) -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters.schema,
    })
}

fn responses_tool_choice(choice: taiyi_llm_core::LlmToolChoice) -> serde_json::Value {
    match choice {
        taiyi_llm_core::LlmToolChoice::Auto => serde_json::json!("auto"),
        taiyi_llm_core::LlmToolChoice::None => serde_json::json!("none"),
        taiyi_llm_core::LlmToolChoice::Required => serde_json::json!("required"),
        taiyi_llm_core::LlmToolChoice::Tool { name } => serde_json::json!({
            "type": "function",
            "name": name,
        }),
    }
}

#[derive(Debug, serde::Deserialize)]
struct OpenAiResponsesResponse {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    output: Vec<ResponsesOutputItem>,
    #[serde(default)]
    usage: Option<ResponsesUsage>,
    #[serde(default)]
    incomplete_details: Option<ResponsesIncompleteDetails>,
    #[serde(default)]
    error: Option<ResponsesErrorObject>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(tag = "type")]
enum ResponsesOutputItem {
    #[serde(rename = "message")]
    Message {
        #[serde(default)]
        content: Vec<ResponsesMessageContent>,
    },
    #[serde(rename = "reasoning")]
    Reasoning {
        #[serde(default)]
        summary: Vec<ResponsesReasoningSummary>,
    },
    #[serde(rename = "function_call")]
    FunctionCall {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        call_id: Option<String>,
        name: String,
        #[serde(default)]
        arguments: String,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, serde::Deserialize)]
#[serde(tag = "type")]
enum ResponsesMessageContent {
    #[serde(rename = "output_text")]
    OutputText { text: String },
    #[serde(rename = "refusal")]
    Refusal {
        #[serde(default)]
        #[allow(dead_code)]
        refusal: String,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, serde::Deserialize)]
#[serde(tag = "type")]
enum ResponsesReasoningSummary {
    #[serde(rename = "summary_text")]
    SummaryText { text: String },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, serde::Deserialize)]
struct ResponsesIncompleteDetails {
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct ResponsesErrorObject {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct ResponsesInputTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u32>,
}

#[derive(Debug, serde::Deserialize)]
struct ResponsesOutputTokensDetails {
    #[serde(default)]
    reasoning_tokens: Option<u32>,
}

#[derive(Debug, serde::Deserialize)]
struct ResponsesUsage {
    #[serde(default)]
    input_tokens: Option<u32>,
    #[serde(default)]
    output_tokens: Option<u32>,
    #[serde(default)]
    total_tokens: Option<u32>,
    #[serde(default)]
    input_tokens_details: Option<ResponsesInputTokensDetails>,
    #[serde(default)]
    output_tokens_details: Option<ResponsesOutputTokensDetails>,
}

impl OpenAiResponsesResponse {
    fn into_llm_response(
        self,
        provider_id: String,
        model: String,
        body_excerpt: String,
        excerpt_chars: usize,
    ) -> Result<taiyi_llm_core::LlmResponse, LlmError> {
        match self.status.as_deref() {
            Some("failed") => {
                let err_obj = self.error.as_ref();
                let kind = classify_responses_error(
                    err_obj.and_then(|e| e.code.as_deref()),
                    err_obj.and_then(|e| e.message.as_deref()),
                );
                let detail = err_obj
                    .and_then(|e| e.message.as_deref())
                    .or_else(|| err_obj.and_then(|e| e.code.as_deref()))
                    .unwrap_or("openai responses request failed");
                return Err(LlmError::provider(
                    kind,
                    Some(provider_id),
                    Some(model),
                    None,
                    Some(bounded_body_excerpt(detail, excerpt_chars)),
                    None,
                ));
            }
            Some("cancelled") => {
                return Err(LlmError::cancelled(
                    "openai responses request was cancelled",
                ));
            }
            _ => {}
        }

        let mut content = Vec::new();
        let mut tool_calls = Vec::new();
        let mut saw_text = false;
        let mut saw_refusal = false;

        for item in self.output {
            match item {
                ResponsesOutputItem::Reasoning { summary } => {
                    let parts: Vec<&str> = summary
                        .iter()
                        .filter_map(|part| match part {
                            ResponsesReasoningSummary::SummaryText { text } if !text.is_empty() => {
                                Some(text.as_str())
                            }
                            _ => None,
                        })
                        .collect();
                    if !parts.is_empty() {
                        content.push(taiyi_llm_core::LlmContentBlock::Thinking(parts.join("\n")));
                    }
                }
                ResponsesOutputItem::Message { content: blocks } => {
                    for block in blocks {
                        match block {
                            ResponsesMessageContent::OutputText { text } if !text.is_empty() => {
                                saw_text = true;
                                content.push(taiyi_llm_core::LlmContentBlock::Text(text));
                            }
                            ResponsesMessageContent::Refusal { .. } => {
                                saw_refusal = true;
                            }
                            _ => {}
                        }
                    }
                }
                ResponsesOutputItem::FunctionCall {
                    id,
                    call_id,
                    name,
                    arguments,
                } => {
                    let resolved_id = call_id
                        .filter(|v| !v.is_empty())
                        .or_else(|| id.filter(|v| !v.is_empty()))
                        .ok_or_else(|| {
                            LlmError::provider(
                                LlmFailureKind::SchemaMismatch,
                                Some(provider_id.clone()),
                                Some(model.clone()),
                                Some(200),
                                Some(body_excerpt.clone()),
                                None,
                            )
                        })?;
                    let arguments_json =
                        parse_tool_arguments(&arguments, &provider_id, &model, &body_excerpt)?;
                    tool_calls.push(taiyi_llm_core::LlmToolCall {
                        id: resolved_id,
                        name,
                        arguments_json,
                    });
                }
                ResponsesOutputItem::Unknown => {}
            }
        }

        let finish_reason = derive_finish_reason(
            self.status.as_deref(),
            self.incomplete_details
                .as_ref()
                .and_then(|d| d.reason.as_deref()),
            !tool_calls.is_empty(),
            saw_refusal && !saw_text,
        );

        Ok(taiyi_llm_core::LlmResponse {
            message: taiyi_llm_core::LlmAssistantMessage {
                content,
                tool_calls,
            },
            usage: self.usage.map(responses_usage),
            finish_reason: Some(finish_reason),
            raw_provider_response: Some(taiyi_llm_core::RawProviderResponse {
                provider_id,
                body_excerpt,
                json: None,
            }),
        })
    }
}

fn parse_tool_arguments(
    arguments: &str,
    provider_id: &str,
    model: &str,
    body_excerpt: &str,
) -> Result<serde_json::Value, LlmError> {
    let value = if arguments.trim().is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_str::<serde_json::Value>(arguments).map_err(|err| {
            LlmError::provider_with_source(
                LlmFailureKind::SchemaMismatch,
                Some(provider_id.to_string()),
                Some(model.to_string()),
                Some(200),
                Some(body_excerpt.to_string()),
                None,
                crate::sse::safe_json_error(err),
            )
        })?
    };
    if !value.is_object() {
        return Err(LlmError::provider(
            LlmFailureKind::SchemaMismatch,
            Some(provider_id.to_string()),
            Some(model.to_string()),
            Some(200),
            Some(body_excerpt.to_string()),
            None,
        ));
    }
    Ok(value)
}

fn derive_finish_reason(
    status: Option<&str>,
    incomplete_reason: Option<&str>,
    has_tool_calls: bool,
    only_refusal: bool,
) -> LlmFinishReason {
    if status == Some("incomplete") {
        return match incomplete_reason {
            Some("max_output_tokens") => LlmFinishReason::Length,
            Some("content_filter") => LlmFinishReason::ContentFilter,
            Some(other) => LlmFinishReason::Other(other.to_string()),
            None => LlmFinishReason::Other("incomplete".to_string()),
        };
    }
    if let Some(other) = status.filter(|s| *s != "completed") {
        return LlmFinishReason::Other(other.to_string());
    }
    if has_tool_calls {
        LlmFinishReason::ToolCalls
    } else if only_refusal {
        LlmFinishReason::ContentFilter
    } else {
        LlmFinishReason::Stop
    }
}

fn responses_usage(usage: ResponsesUsage) -> taiyi_llm_core::LlmUsage {
    let total_tokens =
        usage
            .total_tokens
            .or_else(|| match (usage.input_tokens, usage.output_tokens) {
                (Some(input), Some(output)) => Some(input.saturating_add(output)),
                _ => None,
            });
    taiyi_llm_core::LlmUsage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        total_tokens,
        cached_input_tokens: usage
            .input_tokens_details
            .and_then(|details| details.cached_tokens),
        cache_creation_input_tokens: None,
        reasoning_tokens: usage
            .output_tokens_details
            .and_then(|details| details.reasoning_tokens),
        source: Some(taiyi_llm_core::LlmUsageSource::ProviderReported),
    }
}

fn classify_responses_error(code: Option<&str>, message: Option<&str>) -> LlmFailureKind {
    match code {
        Some("rate_limit_exceeded") => LlmFailureKind::RateLimited {
            retry_after_ms: None,
        },
        Some("insufficient_quota") => LlmFailureKind::QuotaExceeded,
        Some("context_length_exceeded") => LlmFailureKind::ContextOverflow,
        Some("invalid_json_schema") => LlmFailureKind::SchemaMismatch,
        Some(
            "invalid_request_error"
            | "invalid_value"
            | "model_not_found"
            | "missing_required_parameter"
            | "unsupported_parameter",
        ) => LlmFailureKind::InvalidRequest,
        Some("server_error") | Some("timeout") => LlmFailureKind::Transient,
        Some("overloaded") => LlmFailureKind::ProviderOverloaded,
        Some("invalid_api_key") | Some("authentication_error") => LlmFailureKind::AuthRejected,
        _ => {
            let combined = format!("{} {}", code.unwrap_or(""), message.unwrap_or(""));
            let inferred = classify_provider_error(400, None, &combined);
            match inferred {
                LlmFailureKind::InvalidRequest => {
                    let lower = combined.to_ascii_lowercase();
                    if lower.contains("rate limit") {
                        LlmFailureKind::RateLimited {
                            retry_after_ms: None,
                        }
                    } else if lower.contains("invalid_request")
                        || lower.contains("invalid parameter")
                        || lower.contains("missing required")
                        || lower.contains("model_not_found")
                    {
                        LlmFailureKind::InvalidRequest
                    } else {
                        LlmFailureKind::Transient
                    }
                }
                other => other,
            }
        }
    }
}

#[derive(Default)]
struct OpenAiResponsesParser {
    started: bool,
    done: bool,
    saw_tool_call: bool,
    saw_text: bool,
    saw_refusal: bool,
    call_id_by_output_index: BTreeMap<usize, String>,
    call_id_by_item_id: BTreeMap<String, String>,
    started_call_ids: BTreeSet<String>,
    open_call_ids: BTreeSet<String>,
    emitted_args_call_ids: BTreeSet<String>,
}

impl OpenAiResponsesParser {
    fn resolve_call_id(&self, value: &serde_json::Value) -> Option<String> {
        if let Some(item_id) = value.get("item_id").and_then(|v| v.as_str()) {
            if let Some(call_id) = self.call_id_by_item_id.get(item_id) {
                return Some(call_id.clone());
            }
        }
        if let Some(idx) = value
            .get("output_index")
            .and_then(|v| v.as_u64())
            .and_then(|n| usize::try_from(n).ok())
        {
            if let Some(call_id) = self.call_id_by_output_index.get(&idx) {
                return Some(call_id.clone());
            }
        }
        None
    }

    fn register_function_call(
        &mut self,
        output_index: Option<usize>,
        item: &serde_json::Value,
    ) -> Option<(String, String)> {
        let call_id = item
            .get("call_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                item.get("id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
            })?
            .to_string();
        let name = item.get("name").and_then(|v| v.as_str())?.to_string();
        if let Some(idx) = output_index {
            self.call_id_by_output_index.insert(idx, call_id.clone());
        }
        if let Some(item_id) = item
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            self.call_id_by_item_id
                .insert(item_id.to_string(), call_id.clone());
        }
        Some((call_id, name))
    }
}

impl crate::sse::Parser for OpenAiResponsesParser {
    fn record(
        &mut self,
        data: &str,
        cx: &crate::sse::Context,
    ) -> Vec<Result<LlmStreamEvent, LlmError>> {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        if trimmed == "[DONE]" {
            if self.done {
                return Vec::new();
            }
            self.done = true;
            return vec![Err(cx.error(
                LlmFailureKind::Transient,
                "openai responses stream ended before completion event",
            ))];
        }

        let value: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => return vec![Err(cx.schema(trimmed, err))],
        };

        let Some(event_type) = value.get("type").and_then(|v| v.as_str()) else {
            return vec![Err(cx.error(
                LlmFailureKind::SchemaMismatch,
                "openai responses SSE event missing type field",
            ))];
        };

        let mut events = Vec::new();
        if !self.started
            && !matches!(
                event_type,
                "error" | "response.failed" | "response.cancelled"
            )
        {
            self.started = true;
            events.push(Ok(LlmStreamEvent::MessageStart));
        }

        match event_type {
            "response.output_text.delta" => {
                if let Some(delta) = value
                    .get("delta")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    self.saw_text = true;
                    events.push(Ok(LlmStreamEvent::TextDelta(delta.to_string())));
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(delta) = value
                    .get("delta")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    events.push(Ok(LlmStreamEvent::ThinkingDelta(delta.to_string())));
                }
            }
            "response.refusal.delta" | "response.refusal.done" => {
                self.saw_refusal = true;
            }
            "response.output_item.added" => {
                if let Some(item) = value.get("item") {
                    if item.get("type").and_then(|v| v.as_str()) == Some("function_call") {
                        let output_index = value
                            .get("output_index")
                            .and_then(|v| v.as_u64())
                            .and_then(|n| usize::try_from(n).ok());
                        let Some((call_id, name)) = self.register_function_call(output_index, item)
                        else {
                            self.done = true;
                            events.push(Err(cx.error(
                                LlmFailureKind::SchemaMismatch,
                                "openai responses function_call item missing id or name",
                            )));
                            return events;
                        };
                        if self.started_call_ids.insert(call_id.clone()) {
                            self.open_call_ids.insert(call_id.clone());
                            self.saw_tool_call = true;
                            events.push(Ok(LlmStreamEvent::ToolCallStart { id: call_id, name }));
                        }
                    }
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(call_id) = self.resolve_call_id(&value) {
                    if self.open_call_ids.contains(&call_id) {
                        if let Some(delta) = value
                            .get("delta")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            self.emitted_args_call_ids.insert(call_id.clone());
                            events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                                id: call_id,
                                delta: delta.to_string(),
                            }));
                        }
                    }
                }
            }
            "response.function_call_arguments.done" => {
                if let Some(call_id) = self.resolve_call_id(&value) {
                    if self.open_call_ids.contains(&call_id) {
                        if !self.emitted_args_call_ids.contains(&call_id) {
                            if let Some(arguments) = value
                                .get("arguments")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                            {
                                self.emitted_args_call_ids.insert(call_id.clone());
                                events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                                    id: call_id.clone(),
                                    delta: arguments.to_string(),
                                }));
                            }
                        }
                        if self.open_call_ids.remove(&call_id) {
                            events.push(Ok(LlmStreamEvent::ToolCallEnd { id: call_id }));
                        }
                    }
                }
            }
            "response.output_item.done" => {
                if let Some(item) = value.get("item") {
                    if item.get("type").and_then(|v| v.as_str()) == Some("function_call") {
                        let output_index = value
                            .get("output_index")
                            .and_then(|v| v.as_u64())
                            .and_then(|n| usize::try_from(n).ok());
                        let Some((call_id, name)) = self.register_function_call(output_index, item)
                        else {
                            self.done = true;
                            events.push(Err(cx.error(
                                LlmFailureKind::SchemaMismatch,
                                "openai responses function_call item missing id or name",
                            )));
                            return events;
                        };
                        if self.started_call_ids.insert(call_id.clone()) {
                            self.saw_tool_call = true;
                            self.open_call_ids.insert(call_id.clone());
                            events.push(Ok(LlmStreamEvent::ToolCallStart {
                                id: call_id.clone(),
                                name,
                            }));
                        }
                        if self.open_call_ids.contains(&call_id) {
                            if !self.emitted_args_call_ids.contains(&call_id) {
                                if let Some(arguments) = item
                                    .get("arguments")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                {
                                    self.emitted_args_call_ids.insert(call_id.clone());
                                    events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                                        id: call_id.clone(),
                                        delta: arguments.to_string(),
                                    }));
                                }
                            }
                            if self.open_call_ids.remove(&call_id) {
                                events.push(Ok(LlmStreamEvent::ToolCallEnd { id: call_id }));
                            }
                        }
                    }
                }
            }
            "response.completed" | "response.incomplete" => {
                for id in std::mem::take(&mut self.open_call_ids) {
                    events.push(Ok(LlmStreamEvent::ToolCallEnd { id }));
                }
                let response_obj = value.get("response");
                if let Some(usage_val) = response_obj.and_then(|r| r.get("usage")) {
                    if !usage_val.is_null() {
                        match serde_json::from_value::<ResponsesUsage>(usage_val.clone()) {
                            Ok(usage) => {
                                events.push(Ok(LlmStreamEvent::Usage(responses_usage(usage))));
                            }
                            Err(err) => {
                                self.done = true;
                                events.push(Err(cx.schema(trimmed, err)));
                                return events;
                            }
                        }
                    }
                }
                let status = response_obj
                    .and_then(|r| r.get("status"))
                    .and_then(|v| v.as_str())
                    .or(if event_type == "response.incomplete" {
                        Some("incomplete")
                    } else {
                        Some("completed")
                    });
                let incomplete_reason = response_obj
                    .and_then(|r| r.get("incomplete_details"))
                    .and_then(|d| d.get("reason"))
                    .and_then(|v| v.as_str());
                let finish_reason = derive_finish_reason(
                    status,
                    incomplete_reason,
                    self.saw_tool_call,
                    self.saw_refusal && !self.saw_text,
                );
                self.done = true;
                events.push(Ok(LlmStreamEvent::MessageEnd {
                    finish_reason: Some(finish_reason),
                }));
            }
            "response.failed" => {
                self.done = true;
                let err_obj = value.get("response").and_then(|r| r.get("error"));
                let code = err_obj.and_then(|e| e.get("code")).and_then(|v| v.as_str());
                let message = err_obj
                    .and_then(|e| e.get("message"))
                    .and_then(|v| v.as_str());
                let detail = message.or(code).unwrap_or("openai responses stream failed");
                events.push(Err(LlmError::provider(
                    classify_responses_error(code, message),
                    Some(cx.provider.clone()),
                    Some(cx.model.clone()),
                    None,
                    Some(bounded_body_excerpt(detail, cx.excerpt)),
                    None,
                )));
            }
            "error" => {
                self.done = true;
                let err_obj = value.get("error").unwrap_or(&value);
                let code = err_obj.get("code").and_then(|v| v.as_str());
                let message = err_obj.get("message").and_then(|v| v.as_str());
                let detail = message.or(code).unwrap_or("openai responses stream error");
                events.push(Err(LlmError::provider(
                    classify_responses_error(code, message),
                    Some(cx.provider.clone()),
                    Some(cx.model.clone()),
                    None,
                    Some(bounded_body_excerpt(detail, cx.excerpt)),
                    None,
                )));
            }
            "response.cancelled" => {
                self.done = true;
                events.push(Err(LlmError::cancelled(
                    "openai responses stream was cancelled",
                )));
            }
            _ => {}
        }

        events
    }

    fn done(&self) -> bool {
        self.done
    }

    fn on_eof(&mut self, cx: &crate::sse::Context) -> Vec<Result<LlmStreamEvent, LlmError>> {
        vec![Err(cx.error(
            LlmFailureKind::Transient,
            "openai responses stream ended before completion event",
        ))]
    }
}
