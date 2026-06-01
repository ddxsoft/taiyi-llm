use futures_util::StreamExt;
use taiyi_llm_adapters::{AnthropicDriver, AnthropicDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmRequestMetadata, LlmStreamEvent, LlmTool, LlmToolParameterSchema, LlmUsage,
};
use wiremock::{
    matchers::{body_json, method, path},
    Mock, MockServer, ResponseTemplate,
};

fn test_driver(server: &MockServer, api_key: Option<&str>) -> AnthropicDriver {
    AnthropicDriver::new(AnthropicDriverConfig {
        provider_id: "test-anthropic".to_string(),
        base_url: server.uri(),
        model: "claude-test".to_string(),
        api_key: api_key.map(str::to_string),
        anthropic_version: "2023-06-01".to_string(),
        timeout_ms: 5_000,
        response_excerpt_chars: 512,
    })
}

fn empty_request() -> LlmRequest {
    LlmRequest {
        system: None,
        messages: Vec::new(),
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
    }
}

async fn collect_stream(
    driver: &AnthropicDriver,
    req: LlmRequest,
) -> Result<Vec<LlmStreamEvent>, LlmError> {
    let mut stream = driver.stream(req);
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item?);
    }
    Ok(events)
}
