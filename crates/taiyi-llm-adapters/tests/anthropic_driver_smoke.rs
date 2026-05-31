use taiyi_llm_adapters::{AnthropicDriver, AnthropicDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmRequestMetadata, LlmTool, LlmToolParameterSchema,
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

#[tokio::test]
async fn maps_anthropic_tool_use_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{
                "type": "tool_use",
                "id": "toolu_1",
                "name": "read_file",
                "input": { "path": "Cargo.toml" }
            }],
            "stop_reason": "tool_use",
            "usage": { "input_tokens": 5, "output_tokens": 3 }
        })))
        .mount(&server)
        .await;

    let driver = test_driver(&server, Some("sk-ant-test-secret"));
    let response = driver.complete(empty_request()).await.unwrap();

    assert_eq!(response.message.tool_calls[0].id, "toolu_1");
    assert_eq!(response.message.tool_calls[0].name, "read_file");
    assert_eq!(
        response.message.tool_calls[0].arguments_json["path"],
        "Cargo.toml"
    );
    assert_eq!(response.finish_reason, Some(LlmFinishReason::ToolCalls));
}

#[tokio::test]
async fn maps_anthropic_http_error_without_leaking_secret() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(401)
                .set_body_string(r#"{"error":"rejected sk-ant-test-secret"}"#),
        )
        .mount(&server)
        .await;

    let driver = test_driver(&server, Some("sk-ant-test-secret"));
    let err = driver.complete(empty_request()).await.unwrap_err();

    let LlmError::Provider {
        kind,
        status,
        body_excerpt,
        ..
    } = &err
    else {
        panic!("expected provider error");
    };

    assert_eq!(*kind, LlmFailureKind::AuthRejected);
    assert_eq!(*status, Some(401));
    assert!(!body_excerpt
        .as_ref()
        .unwrap()
        .contains("sk-ant-test-secret"));
    assert!(!format!("{err:?}").contains("sk-ant-test-secret"));
    assert!(!format!("{err}").contains("sk-ant-test-secret"));
}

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
        messages: Vec::new(),
        system: None,
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
    }
}
