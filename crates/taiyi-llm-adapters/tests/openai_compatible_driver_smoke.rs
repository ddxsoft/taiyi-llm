use taiyi_llm_adapters::{OpenAiCompatibleDriver, OpenAiCompatibleDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmMessage, LlmRequest, LlmRequestMetadata, LlmTool, LlmToolCall,
    LlmToolParameterSchema,
};
use wiremock::{
    matchers::{method, path},
    Mock, MockServer, ResponseTemplate,
};

#[tokio::test]
async fn sends_openai_chat_completion_shape_with_system_tools_and_null_assistant_content() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "cmpl-1",
            "choices": [{
                "message": { "role": "assistant", "content": "done" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5 }
        })))
        .mount(&server)
        .await;

    let driver = OpenAiCompatibleDriver::new(OpenAiCompatibleDriverConfig {
        provider_id: "test-openai".to_string(),
        base_url: server.uri(),
        model: "gpt-test".to_string(),
        api_key: Some("sk-test-secret".to_string()),
        timeout_ms: 5_000,
        response_excerpt_chars: 512,
    });

    let req = LlmRequest {
        system: Some(vec![LlmContentBlock::Text("system prompt".to_string())]),
        messages: vec![
            LlmMessage::User {
                content: vec![LlmContentBlock::Text("hello".to_string())],
            },
            LlmMessage::Assistant {
                content: None,
                tool_calls: vec![LlmToolCall {
                    id: "call-1".to_string(),
                    name: "read_file".to_string(),
                    arguments_json: serde_json::json!({"path": "Cargo.toml"}),
                }],
            },
        ],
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
    assert_eq!(response.usage.as_ref().unwrap().total_tokens, Some(5));
    assert!(!format!("{response:?}").contains("sk-test-secret"));
}
