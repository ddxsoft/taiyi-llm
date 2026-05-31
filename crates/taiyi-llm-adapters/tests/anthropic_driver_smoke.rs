use taiyi_llm_adapters::{AnthropicDriver, AnthropicDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmMessage, LlmRequest, LlmRequestMetadata, LlmTool,
    LlmToolParameterSchema,
};
use wiremock::{
    matchers::{method, path},
    Mock, MockServer, ResponseTemplate,
};

#[tokio::test]
async fn sends_anthropic_message_shape_with_system_and_tools() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "text", "text": "done" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 4, "output_tokens": 2 }
        })))
        .mount(&server)
        .await;

    let driver = AnthropicDriver::new(AnthropicDriverConfig {
        provider_id: "test-anthropic".to_string(),
        base_url: server.uri(),
        model: "claude-test".to_string(),
        api_key: Some("sk-ant-test-secret".to_string()),
        anthropic_version: "2023-06-01".to_string(),
        timeout_ms: 5_000,
        response_excerpt_chars: 512,
    });

    let req = LlmRequest {
        system: Some(vec![LlmContentBlock::Text("system prompt".to_string())]),
        messages: vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hello".to_string())],
        }],
        tools: vec![LlmTool {
            name: "read_file".to_string(),
            description: Some("Read a file".to_string()),
            parameters: LlmToolParameterSchema {
                schema: serde_json::json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }),
            },
        }],
        response_format: None,
        temperature: Some(0.1),
        max_tokens: Some(128),
        metadata: LlmRequestMetadata::default(),
    };

    let response = driver.complete(req).await.unwrap();

    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("done".to_string())]
    );
    let usage = response.usage.as_ref().unwrap();
    assert_eq!(usage.input_tokens, Some(4));
    assert_eq!(usage.output_tokens, Some(2));
    assert_eq!(usage.total_tokens, Some(6));
    assert!(!format!("{response:?}").contains("sk-ant-test-secret"));
}
