use std::{
    collections::{BTreeMap, BTreeSet},
    pin::Pin,
};

use futures_core::Stream;
use futures_util::{stream, StreamExt};
use taiyi_llm_core::{LlmError, LlmFailureKind, LlmFinishReason, LlmStreamEvent, LlmUsage};

use crate::{
    error_classification::{bounded_body_excerpt, classify_provider_error},
    http_common::{self, HttpEndpoint},
    media::{self, ImageInputPolicy},
    HttpTransportPolicy, SharedHttpClient,
};

const MAX_GEMINI_MODEL_LEN: usize = 128;
const MAX_GEMINI_STOP_SEQUENCES: usize = 5;

#[derive(Clone)]
pub struct GeminiDriverConfig {
    pub provider_id: String,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_ms: u64,
    pub response_excerpt_chars: usize,
}

#[derive(Clone)]
pub struct GeminiDriver {
    config: GeminiDriverConfig,
    client: reqwest::Client,
    transport_policy: HttpTransportPolicy,
    image_policy: ImageInputPolicy,
    stream_idle_timeout_ms: Option<u64>,
    provider_options: serde_json::Map<String, serde_json::Value>,
}

impl std::fmt::Debug for GeminiDriverConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiDriverConfig")
            .field("provider_id", &self.provider_id)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("timeout_ms", &self.timeout_ms)
            .field("response_excerpt_chars", &self.response_excerpt_chars)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for GeminiDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.config.fmt(f)
    }
}

impl GeminiDriver {
    pub fn new(config: GeminiDriverConfig) -> Self {
        Self::new_with_transport_policy(config, HttpTransportPolicy::default())
    }

    pub fn new_with_transport_policy(
        config: GeminiDriverConfig,
        transport_policy: HttpTransportPolicy,
    ) -> Self {
        Self::with_http_client(config, SharedHttpClient::default_client(), transport_policy)
    }

    /// Constructs a driver reusing a shared connection pool across calls and credential rotations.
    pub fn with_http_client(
        config: GeminiDriverConfig,
        shared_client: SharedHttpClient,
        transport_policy: HttpTransportPolicy,
    ) -> Self {
        Self {
            config,
            client: shared_client.client().clone(),
            transport_policy,
            image_policy: ImageInputPolicy::default(),
            stream_idle_timeout_ms: None,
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

    /// Optional provider extensions, validated separately from standard request fields.
    ///
    /// Supported keys:
    /// - `thinking_config`: object with optional `thinking_budget` (`i32 >= -1`),
    ///   `thinking_level` (`minimal|low|medium|high`), and/or `include_thoughts` (`bool`).
    pub fn with_provider_options(
        mut self,
        options: serde_json::Map<String, serde_json::Value>,
    ) -> Result<Self, LlmError> {
        for (name, value) in &options {
            let valid = match name.as_str() {
                "thinking_config" => validate_thinking_config(value),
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

fn validate_thinking_config(value: &serde_json::Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    if object.is_empty() {
        return false;
    }
    object.iter().all(|(k, v)| match k.as_str() {
        "thinking_budget" => v
            .as_i64()
            .is_some_and(|n| n >= -1 && n <= i64::from(i32::MAX)),
        "thinking_level" => matches!(v.as_str(), Some("minimal" | "low" | "medium" | "high")),
        "include_thoughts" => v.is_boolean(),
        _ => false,
    })
}

fn normalize_gemini_model(raw: &str) -> Result<&str, LlmError> {
    let model = raw.strip_prefix("models/").unwrap_or(raw);
    if model.is_empty()
        || model.len() > MAX_GEMINI_MODEL_LEN
        || model.contains("..")
        || !model.as_bytes()[0].is_ascii_alphanumeric()
        || !model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(LlmError::unsupported(
            "invalid gemini model identifier; expected 1..=128 ASCII alphanumeric, '-', '_', or '.' characters starting with an alphanumeric character",
        ));
    }
    Ok(model)
}

#[async_trait::async_trait]
impl taiyi_llm_core::LlmDriver for GeminiDriver {
    async fn complete(
        &self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Result<taiyi_llm_core::LlmResponse, LlmError> {
        let model = validate_gemini_request(&self.config.model, &req)?;
        let timeout_ms = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!(
            "{}/models/{model}:generateContent",
            self.config.base_url.trim_end_matches('/')
        );
        let body = self.request_body(req)?;
        let mut request = self.client.post(url).json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.header("x-goog-api-key", api_key);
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

        let parsed: GeminiGenerateContentResponse =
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

impl GeminiDriver {
    fn request_body(&self, req: taiyi_llm_core::LlmRequest) -> Result<serde_json::Value, LlmError> {
        let mut total_image_bytes = 0usize;
        let system_instruction = if let Some(system) = req.system {
            media::validate_no_images(&system, "system prompt")?;
            let text = http_common::text_from_blocks(&system);
            (!text.is_empty()).then(|| {
                serde_json::json!({
                    "parts": [{ "text": text }]
                })
            })
        } else {
            None
        };

        let contents = gemini_contents(req.messages, self.image_policy, &mut total_image_bytes)?;

        let mut body = serde_json::json!({
            "contents": contents,
        });
        let object = body.as_object_mut().expect("request body is an object");

        if let Some(sys) = system_instruction {
            object.insert("systemInstruction".to_string(), sys);
        }

        if !req.tools.is_empty() {
            let declarations: Vec<_> = req.tools.into_iter().map(gemini_tool_declaration).collect();
            object.insert(
                "tools".to_string(),
                serde_json::json!([{ "functionDeclarations": declarations }]),
            );
            if let Some(tool_choice) = req.tool_choice {
                object.insert(
                    "toolConfig".to_string(),
                    serde_json::json!({
                        "functionCallingConfig": gemini_tool_choice(tool_choice),
                    }),
                );
            }
        }

        let mut generation_config = serde_json::Map::new();
        if let Some(temperature) = req.temperature {
            generation_config.insert("temperature".to_string(), serde_json::json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            generation_config.insert("topP".to_string(), serde_json::json!(top_p));
        }
        if let Some(max_tokens) = req.max_tokens {
            generation_config.insert("maxOutputTokens".to_string(), serde_json::json!(max_tokens));
        }
        if let Some(stop_sequences) = req.stop_sequences {
            if !stop_sequences.is_empty() {
                generation_config.insert(
                    "stopSequences".to_string(),
                    serde_json::json!(stop_sequences),
                );
            }
        }
        if let Some(seed) = req.seed {
            generation_config.insert("seed".to_string(), serde_json::json!(seed));
        }
        match req.response_format {
            None | Some(taiyi_llm_core::LlmResponseFormat::Text) => {}
            Some(taiyi_llm_core::LlmResponseFormat::JsonObject) => {
                generation_config.insert(
                    "responseMimeType".to_string(),
                    serde_json::json!("application/json"),
                );
            }
            Some(taiyi_llm_core::LlmResponseFormat::JsonSchema { schema, .. }) => {
                generation_config.insert(
                    "responseMimeType".to_string(),
                    serde_json::json!("application/json"),
                );
                generation_config.insert("responseJsonSchema".to_string(), schema);
            }
        }
        if let Some(thinking_opt) = self.provider_options.get("thinking_config") {
            generation_config.insert(
                "thinkingConfig".to_string(),
                serialize_thinking_config(thinking_opt),
            );
        }

        if !generation_config.is_empty() {
            object.insert(
                "generationConfig".to_string(),
                serde_json::Value::Object(generation_config),
            );
        }

        Ok(body)
    }

    async fn open_stream(
        self,
        req: taiyi_llm_core::LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        let model = match validate_gemini_request(&self.config.model, &req) {
            Ok(model) => model.to_string(),
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        };
        let timeout_ms = req
            .metadata
            .timeout_override_ms
            .unwrap_or(self.config.timeout_ms);
        let url = format!(
            "{}/models/{model}:streamGenerateContent?alt=sse",
            self.config.base_url.trim_end_matches('/')
        );
        let body = match self.request_body(req) {
            Ok(body) => body,
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        };
        let mut request = self.client.post(url).json(&body);

        if let Some(api_key) = &self.config.api_key {
            request = request.header("x-goog-api-key", api_key);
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
            GeminiParser::default(),
        )
        .await
    }
}

fn validate_gemini_request<'a>(
    raw_model: &'a str,
    req: &taiyi_llm_core::LlmRequest,
) -> Result<&'a str, LlmError> {
    let model = normalize_gemini_model(raw_model)?;
    crate::sse::validate_request(req)?;
    if req.messages.is_empty() {
        return Err(LlmError::unsupported(
            "gemini request requires at least one message",
        ));
    }
    if let Some(stops) = &req.stop_sequences {
        if stops.len() > MAX_GEMINI_STOP_SEQUENCES {
            return Err(LlmError::unsupported(
                "stop_sequences cannot contain more than 5 entries for gemini",
            ));
        }
    }
    if let Some(seed) = req.seed {
        if seed > i32::MAX as u64 {
            return Err(LlmError::unsupported("seed must be <= i32::MAX for gemini"));
        }
    }
    Ok(model)
}

fn serialize_thinking_config(value: &serde_json::Value) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    if let Some(obj) = value.as_object() {
        if let Some(budget) = obj.get("thinking_budget") {
            out.insert("thinkingBudget".to_string(), budget.clone());
        }
        if let Some(level) = obj.get("thinking_level") {
            out.insert("thinkingLevel".to_string(), level.clone());
        }
        if let Some(include) = obj.get("include_thoughts") {
            out.insert("includeThoughts".to_string(), include.clone());
        }
    }
    serde_json::Value::Object(out)
}

fn gemini_contents(
    messages: Vec<taiyi_llm_core::LlmMessage>,
    image_policy: ImageInputPolicy,
    total_image_bytes: &mut usize,
) -> Result<Vec<serde_json::Value>, LlmError> {
    let mut contents = Vec::with_capacity(messages.len());
    let mut tool_name_by_id: BTreeMap<String, String> = BTreeMap::new();
    let mut pending_tool_parts: Vec<serde_json::Value> = Vec::new();

    for message in messages {
        match message {
            taiyi_llm_core::LlmMessage::Tool {
                tool_call_id,
                content,
            } => {
                media::validate_no_images(&content, "gemini tool message")?;
                let Some(fn_name) = tool_name_by_id.get(&tool_call_id).cloned() else {
                    return Err(LlmError::unsupported(
                        "gemini tool message references unknown tool_call_id; prior assistant tool_calls must declare it",
                    ));
                };
                let text = http_common::text_from_blocks(&content);
                let response_obj = match serde_json::from_str::<serde_json::Value>(&text) {
                    Ok(obj @ serde_json::Value::Object(_)) => obj,
                    _ => serde_json::json!({ "output": text }),
                };
                pending_tool_parts.push(serde_json::json!({
                    "functionResponse": {
                        "id": tool_call_id,
                        "name": fn_name,
                        "response": response_obj,
                    }
                }));
            }
            other => {
                if !pending_tool_parts.is_empty() {
                    contents.push(serde_json::json!({
                        "role": "user",
                        "parts": std::mem::take(&mut pending_tool_parts),
                    }));
                }
                match other {
                    taiyi_llm_core::LlmMessage::User { content } => {
                        let mut parts = Vec::with_capacity(content.len());
                        for block in &content {
                            match block {
                                taiyi_llm_core::LlmContentBlock::Text(text)
                                | taiyi_llm_core::LlmContentBlock::Thinking(text) => {
                                    parts.push(serde_json::json!({ "text": text }));
                                }
                                taiyi_llm_core::LlmContentBlock::Image { media_type, source } => {
                                    parts.push(media::encode_gemini_image(
                                        media_type,
                                        source,
                                        image_policy,
                                        total_image_bytes,
                                    )?);
                                }
                            }
                        }
                        if parts.is_empty() {
                            return Err(LlmError::unsupported(
                                "gemini user message must contain at least one content block",
                            ));
                        }
                        contents.push(serde_json::json!({
                            "role": "user",
                            "parts": parts,
                        }));
                    }
                    taiyi_llm_core::LlmMessage::Assistant {
                        content,
                        tool_calls,
                    } => {
                        let mut parts = Vec::new();
                        if let Some(blocks) = content.as_deref() {
                            media::validate_no_images(blocks, "assistant message")?;
                            for block in blocks {
                                if let taiyi_llm_core::LlmContentBlock::Text(text) = block {
                                    parts.push(serde_json::json!({ "text": text }));
                                }
                            }
                        }
                        for call in tool_calls {
                            if !call.arguments_json.is_object() {
                                return Err(LlmError::unsupported(
                                    "gemini assistant tool_call arguments must be a JSON object",
                                ));
                            }
                            tool_name_by_id.insert(call.id.clone(), call.name.clone());
                            parts.push(serde_json::json!({
                                "functionCall": {
                                    "id": call.id,
                                    "name": call.name,
                                    "args": call.arguments_json,
                                }
                            }));
                        }
                        if !parts.is_empty() {
                            contents.push(serde_json::json!({
                                "role": "model",
                                "parts": parts,
                            }));
                        }
                    }
                    taiyi_llm_core::LlmMessage::Tool { .. } => {
                        unreachable!("tool messages are handled in the outer arm")
                    }
                }
            }
        }
    }

    if !pending_tool_parts.is_empty() {
        contents.push(serde_json::json!({
            "role": "user",
            "parts": pending_tool_parts,
        }));
    }

    if contents.is_empty() {
        return Err(LlmError::unsupported(
            "gemini request requires at least one non-empty content turn",
        ));
    }

    Ok(contents)
}

fn gemini_tool_declaration(tool: taiyi_llm_core::LlmTool) -> serde_json::Value {
    let mut decl = serde_json::Map::new();
    decl.insert("name".to_string(), serde_json::Value::String(tool.name));
    if let Some(desc) = tool.description {
        decl.insert("description".to_string(), serde_json::Value::String(desc));
    }
    decl.insert("parametersJsonSchema".to_string(), tool.parameters.schema);
    serde_json::Value::Object(decl)
}

fn gemini_tool_choice(choice: taiyi_llm_core::LlmToolChoice) -> serde_json::Value {
    match choice {
        taiyi_llm_core::LlmToolChoice::Auto => serde_json::json!({ "mode": "AUTO" }),
        taiyi_llm_core::LlmToolChoice::None => serde_json::json!({ "mode": "NONE" }),
        taiyi_llm_core::LlmToolChoice::Required => serde_json::json!({ "mode": "ANY" }),
        taiyi_llm_core::LlmToolChoice::Tool { name } => serde_json::json!({
            "mode": "ANY",
            "allowedFunctionNames": [name],
        }),
    }
}

#[derive(Debug, serde::Deserialize)]
struct GeminiGenerateContentResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(default, rename = "promptFeedback")]
    prompt_feedback: Option<GeminiPromptFeedback>,
    #[serde(default, rename = "usageMetadata")]
    usage_metadata: Option<GeminiUsageMetadata>,
    #[serde(default)]
    error: Option<GeminiErrorBody>,
}

#[derive(Debug, serde::Deserialize)]
struct GeminiErrorBody {
    #[serde(default)]
    code: Option<u16>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    status: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct GeminiPromptFeedback {
    #[serde(default, rename = "blockReason")]
    block_reason: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct GeminiCandidate {
    #[serde(default)]
    content: Option<GeminiContent>,
    #[serde(default, rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct GeminiContent {
    #[serde(default)]
    parts: Vec<GeminiPart>,
}

#[derive(Debug, serde::Deserialize)]
struct GeminiPart {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thought: Option<bool>,
    #[serde(default, rename = "functionCall")]
    function_call: Option<GeminiFunctionCall>,
}

#[derive(Debug, serde::Deserialize)]
struct GeminiFunctionCall {
    #[serde(default)]
    id: Option<String>,
    name: String,
    #[serde(default)]
    args: Option<serde_json::Value>,
}

#[derive(Debug, Default, Clone, Copy, serde::Deserialize)]
struct GeminiUsageMetadata {
    #[serde(default, rename = "promptTokenCount")]
    prompt_token_count: Option<u32>,
    #[serde(default, rename = "cachedContentTokenCount")]
    cached_content_token_count: Option<u32>,
    #[serde(default, rename = "candidatesTokenCount")]
    candidates_token_count: Option<u32>,
    #[serde(default, rename = "thoughtsTokenCount")]
    thoughts_token_count: Option<u32>,
    #[serde(default, rename = "totalTokenCount")]
    total_token_count: Option<u32>,
}

impl GeminiGenerateContentResponse {
    fn into_llm_response(
        self,
        provider_id: String,
        model: String,
        body_excerpt: String,
    ) -> Result<taiyi_llm_core::LlmResponse, LlmError> {
        if let Some(err_body) = self.error {
            return Err(gemini_embedded_error(
                &err_body,
                &provider_id,
                &model,
                &body_excerpt,
            ));
        }

        let usage = self.usage_metadata.as_ref().map(normalize_gemini_usage);

        let Some(candidate) = self.candidates.into_iter().next() else {
            if self
                .prompt_feedback
                .as_ref()
                .and_then(|pf| pf.block_reason.as_deref())
                .is_some_and(is_effective_block_reason)
            {
                return Ok(taiyi_llm_core::LlmResponse {
                    message: taiyi_llm_core::LlmAssistantMessage {
                        content: Vec::new(),
                        tool_calls: Vec::new(),
                    },
                    usage,
                    finish_reason: Some(LlmFinishReason::ContentFilter),
                    raw_provider_response: Some(taiyi_llm_core::RawProviderResponse {
                        provider_id,
                        body_excerpt,
                        json: None,
                    }),
                });
            }
            return Err(LlmError::provider(
                LlmFailureKind::SchemaMismatch,
                Some(provider_id),
                Some(model),
                Some(200),
                Some(body_excerpt),
                None,
            ));
        };

        let mut content = Vec::new();
        let mut tool_calls = Vec::new();
        let mut call_seq = 0usize;

        if let Some(cand_content) = candidate.content {
            let mut used_ids: BTreeSet<String> = cand_content
                .parts
                .iter()
                .filter_map(|p| p.function_call.as_ref())
                .filter_map(|fc| fc.id.as_ref())
                .filter(|id| !id.is_empty())
                .cloned()
                .collect();

            for part in cand_content.parts {
                if let Some(fc) = part.function_call {
                    if fc.name.trim().is_empty() {
                        return Err(LlmError::provider(
                            LlmFailureKind::SchemaMismatch,
                            Some(provider_id),
                            Some(model),
                            Some(200),
                            Some(body_excerpt),
                            None,
                        ));
                    }
                    let args = match fc.args {
                        None => serde_json::json!({}),
                        Some(obj @ serde_json::Value::Object(_)) => obj,
                        Some(_) => {
                            return Err(LlmError::provider(
                                LlmFailureKind::SchemaMismatch,
                                Some(provider_id),
                                Some(model),
                                Some(200),
                                Some(body_excerpt),
                                None,
                            ));
                        }
                    };
                    let id = allocate_call_id(fc.id, &mut used_ids, &mut call_seq);
                    tool_calls.push(taiyi_llm_core::LlmToolCall {
                        id,
                        name: fc.name,
                        arguments_json: args,
                    });
                } else if let Some(text) = part.text.filter(|s| !s.is_empty()) {
                    if part.thought == Some(true) {
                        content.push(taiyi_llm_core::LlmContentBlock::Thinking(text));
                    } else {
                        content.push(taiyi_llm_core::LlmContentBlock::Text(text));
                    }
                }
            }
        }

        let finish_reason = candidate
            .finish_reason
            .filter(|r| is_effective_finish_reason(r))
            .map(|r| gemini_finish_reason(r, !tool_calls.is_empty()));

        Ok(taiyi_llm_core::LlmResponse {
            message: taiyi_llm_core::LlmAssistantMessage {
                content,
                tool_calls,
            },
            usage,
            finish_reason,
            raw_provider_response: Some(taiyi_llm_core::RawProviderResponse {
                provider_id,
                body_excerpt,
                json: None,
            }),
        })
    }
}

fn is_effective_finish_reason(reason: &str) -> bool {
    !reason.is_empty() && reason != "FINISH_REASON_UNSPECIFIED"
}

fn is_effective_block_reason(reason: &str) -> bool {
    !reason.is_empty() && reason != "BLOCK_REASON_UNSPECIFIED"
}

fn allocate_call_id(
    explicit: Option<String>,
    used_ids: &mut BTreeSet<String>,
    seq: &mut usize,
) -> String {
    if let Some(id) = explicit.filter(|s| !s.is_empty()) {
        used_ids.insert(id.clone());
        return id;
    }
    loop {
        let candidate = format!("gemini_call_{}", *seq);
        *seq += 1;
        if used_ids.insert(candidate.clone()) {
            return candidate;
        }
    }
}

fn grpc_status_to_http_code(status: Option<&str>) -> u16 {
    match status {
        Some("UNAUTHENTICATED") => 401,
        Some("PERMISSION_DENIED") => 403,
        Some("INVALID_ARGUMENT") | Some("FAILED_PRECONDITION") => 400,
        Some("RESOURCE_EXHAUSTED") => 429,
        Some("UNAVAILABLE") => 503,
        Some("DEADLINE_EXCEEDED") => 504,
        _ => 500,
    }
}

fn gemini_embedded_error(
    err_body: &GeminiErrorBody,
    provider_id: &str,
    model: &str,
    body_excerpt: &str,
) -> LlmError {
    let status = err_body
        .code
        .unwrap_or_else(|| grpc_status_to_http_code(err_body.status.as_deref()));
    let combined = format!(
        "{} {}",
        err_body.status.as_deref().unwrap_or(""),
        err_body.message.as_deref().unwrap_or("")
    );
    let kind = classify_provider_error(status, None, &combined);
    LlmError::provider(
        kind,
        Some(provider_id.to_string()),
        Some(model.to_string()),
        err_body.code,
        Some(body_excerpt.to_string()),
        None,
    )
}

fn normalize_gemini_usage(usage: &GeminiUsageMetadata) -> LlmUsage {
    let input_tokens = usage.prompt_token_count;
    let cached_input_tokens = usage.cached_content_token_count;
    let has_any_output =
        usage.candidates_token_count.is_some() || usage.thoughts_token_count.is_some();
    let output_tokens = has_any_output.then(|| {
        usage
            .candidates_token_count
            .unwrap_or(0)
            .saturating_add(usage.thoughts_token_count.unwrap_or(0))
    });
    let total_tokens = usage
        .total_token_count
        .or_else(|| match (input_tokens, output_tokens) {
            (Some(input), Some(output)) => Some(input.saturating_add(output)),
            _ => None,
        });
    LlmUsage {
        input_tokens,
        output_tokens,
        total_tokens,
        cached_input_tokens,
        cache_creation_input_tokens: None,
        reasoning_tokens: usage.thoughts_token_count,
        source: Some(taiyi_llm_core::LlmUsageSource::ProviderReported),
    }
}

fn gemini_finish_reason(reason: String, has_tool_calls: bool) -> LlmFinishReason {
    match reason.as_str() {
        "STOP" => {
            if has_tool_calls {
                LlmFinishReason::ToolCalls
            } else {
                LlmFinishReason::Stop
            }
        }
        "MAX_TOKENS" => LlmFinishReason::Length,
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "IMAGE_SAFETY" => {
            LlmFinishReason::ContentFilter
        }
        _ => LlmFinishReason::Other(reason),
    }
}

#[derive(Default)]
struct GeminiParser {
    started: bool,
    done: bool,
    saw_tool_call: bool,
    saw_terminal_signal: bool,
    raw_finish_reason: Option<String>,
    prompt_blocked: bool,
    tool_call_seq: usize,
    seen_call_ids: BTreeSet<String>,
    latest_usage: Option<LlmUsage>,
    last_emitted_usage: Option<LlmUsage>,
}

impl crate::sse::Parser for GeminiParser {
    fn record(
        &mut self,
        data: &str,
        cx: &crate::sse::Context,
    ) -> Vec<Result<LlmStreamEvent, LlmError>> {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let frame: GeminiGenerateContentResponse = match serde_json::from_str(trimmed) {
            Ok(frame) => frame,
            Err(err) => {
                self.done = true;
                return vec![Err(cx.schema(trimmed, err))];
            }
        };

        if let Some(err_body) = frame.error {
            self.done = true;
            let excerpt = bounded_body_excerpt(
                err_body
                    .message
                    .as_deref()
                    .or(err_body.status.as_deref())
                    .unwrap_or(trimmed),
                cx.excerpt,
            );
            return vec![Err(gemini_embedded_error(
                &err_body,
                &cx.provider,
                &cx.model,
                &excerpt,
            ))];
        }

        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            events.push(Ok(LlmStreamEvent::MessageStart));
        }

        if frame
            .prompt_feedback
            .as_ref()
            .and_then(|pf| pf.block_reason.as_deref())
            .is_some_and(is_effective_block_reason)
        {
            self.prompt_blocked = true;
            self.saw_terminal_signal = true;
        }

        if let Some(candidate) = frame.candidates.into_iter().next() {
            if let Some(content) = candidate.content {
                for part in &content.parts {
                    if let Some(id) = part
                        .function_call
                        .as_ref()
                        .and_then(|fc| fc.id.as_ref())
                        .filter(|s| !s.is_empty())
                    {
                        self.seen_call_ids.insert(id.clone());
                    }
                }
                for part in content.parts {
                    if let Some(fc) = part.function_call {
                        if fc.name.trim().is_empty() {
                            self.done = true;
                            events.push(Err(cx.error(
                                LlmFailureKind::SchemaMismatch,
                                "gemini functionCall name must not be empty",
                            )));
                            return events;
                        }
                        let args = match fc.args {
                            None => serde_json::json!({}),
                            Some(obj @ serde_json::Value::Object(_)) => obj,
                            Some(_) => {
                                self.done = true;
                                events.push(Err(cx.error(
                                    LlmFailureKind::SchemaMismatch,
                                    "gemini functionCall args must be a JSON object",
                                )));
                                return events;
                            }
                        };
                        let id = allocate_call_id(
                            fc.id,
                            &mut self.seen_call_ids,
                            &mut self.tool_call_seq,
                        );
                        self.saw_tool_call = true;
                        events.push(Ok(LlmStreamEvent::ToolCallStart {
                            id: id.clone(),
                            name: fc.name,
                        }));
                        events.push(Ok(LlmStreamEvent::ToolCallArgumentsDelta {
                            id: id.clone(),
                            delta: args.to_string(),
                        }));
                        events.push(Ok(LlmStreamEvent::ToolCallEnd { id }));
                    } else if let Some(text) = part.text.filter(|s| !s.is_empty()) {
                        if part.thought == Some(true) {
                            events.push(Ok(LlmStreamEvent::ThinkingDelta(text)));
                        } else {
                            events.push(Ok(LlmStreamEvent::TextDelta(text)));
                        }
                    }
                }
            }
            if let Some(reason) = candidate
                .finish_reason
                .filter(|r| is_effective_finish_reason(r))
            {
                self.raw_finish_reason = Some(reason);
                self.saw_terminal_signal = true;
            }
        }

        if let Some(usage_meta) = frame.usage_metadata.as_ref() {
            let usage = normalize_gemini_usage(usage_meta);
            self.latest_usage = Some(usage.clone());
            if self.last_emitted_usage.as_ref() != Some(&usage) {
                self.last_emitted_usage = Some(usage.clone());
                events.push(Ok(LlmStreamEvent::Usage(usage)));
            }
        }

        events
    }

    fn done(&self) -> bool {
        self.done
    }

    fn on_eof(&mut self, cx: &crate::sse::Context) -> Vec<Result<LlmStreamEvent, LlmError>> {
        self.done = true;
        if !self.started || !self.saw_terminal_signal {
            return vec![Err(cx.error(
                LlmFailureKind::Transient,
                "gemini stream ended before finishReason",
            ))];
        }
        let mut events = Vec::new();
        if let Some(usage) = &self.latest_usage {
            if self.last_emitted_usage.as_ref() != Some(usage) {
                events.push(Ok(LlmStreamEvent::Usage(usage.clone())));
            }
        }
        let finish_reason = if let Some(reason) = self.raw_finish_reason.take() {
            Some(gemini_finish_reason(reason, self.saw_tool_call))
        } else if self.prompt_blocked {
            Some(LlmFinishReason::ContentFilter)
        } else {
            None
        };
        events.push(Ok(LlmStreamEvent::MessageEnd { finish_reason }));
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_gemini_usage_preserves_reasoning_subset_invariant_across_edges() {
        // 1. Only candidatesTokenCount
        let u1 = normalize_gemini_usage(&GeminiUsageMetadata {
            prompt_token_count: Some(10),
            candidates_token_count: Some(25),
            ..Default::default()
        });
        assert_eq!(u1.output_tokens, Some(25));
        assert_eq!(u1.reasoning_tokens, None);
        assert_eq!(u1.total_tokens, Some(35));

        // 2. Only thoughtsTokenCount
        let u2 = normalize_gemini_usage(&GeminiUsageMetadata {
            prompt_token_count: Some(10),
            thoughts_token_count: Some(15),
            ..Default::default()
        });
        assert_eq!(u2.output_tokens, Some(15));
        assert_eq!(u2.reasoning_tokens, Some(15));
        assert_eq!(u2.total_tokens, Some(25));

        // 3. Neither output field present
        let u3 = normalize_gemini_usage(&GeminiUsageMetadata {
            prompt_token_count: Some(10),
            ..Default::default()
        });
        assert_eq!(u3.output_tokens, None);
        assert_eq!(u3.reasoning_tokens, None);
        assert_eq!(u3.total_tokens, None);

        // 4. u32::MAX saturation keeps reasoning_tokens <= output_tokens without overflow
        let u4 = normalize_gemini_usage(&GeminiUsageMetadata {
            prompt_token_count: Some(u32::MAX),
            candidates_token_count: Some(u32::MAX),
            thoughts_token_count: Some(500),
            ..Default::default()
        });
        assert_eq!(u4.output_tokens, Some(u32::MAX));
        assert_eq!(u4.reasoning_tokens, Some(500));
        assert!(u4.reasoning_tokens.unwrap() <= u4.output_tokens.unwrap());
        assert_eq!(u4.total_tokens, Some(u32::MAX));
    }
}
