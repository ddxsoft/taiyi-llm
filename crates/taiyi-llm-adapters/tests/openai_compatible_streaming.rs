use futures_util::StreamExt;
use taiyi_llm_adapters::{OpenAiCompatibleDriver, OpenAiCompatibleDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFinishReason, LlmMessage, LlmRequest,
    LlmRequestMetadata, LlmStreamEvent, LlmTool, LlmToolParameterSchema, LlmUsage,
};
use wiremock::{
    matchers::{body_json, method, path},
    Mock, MockServer, ResponseTemplate,
};

fn test_driver(server: &MockServer, api_key: Option<&str>) -> OpenAiCompatibleDriver {
    OpenAiCompatibleDriver::new(OpenAiCompatibleDriverConfig {
        provider_id: "test-openai".to_string(),
        base_url: server.uri(),
        model: "gpt-test".to_string(),
        api_key: api_key.map(str::to_string),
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
    driver: &OpenAiCompatibleDriver,
    req: LlmRequest,
) -> Result<Vec<LlmStreamEvent>, LlmError> {
    let mut stream = driver.stream(req);
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item?);
    }
    Ok(events)
}

#[tokio::test]
async fn sends_openai_streaming_chat_completion_shape() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-test",
            "messages": [
                { "role": "user", "content": "hello" }
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } },
                        "required": ["path"]
                    }
                }
            }],
            "stream": true,
            "stream_options": { "include_usage": true }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
             data: [DONE]\n\n",
        ))
        .mount(&server)
        .await;

    let req = LlmRequest {
        system: None,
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
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
    };

    let events = collect_stream(&test_driver(&server, None), req)
        .await
        .unwrap();

    assert_eq!(
        events,
        vec![
            LlmStreamEvent::MessageStart,
            LlmStreamEvent::TextDelta("hi".to_string()),
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            },
        ]
    );
}

#[tokio::test]
async fn maps_ordered_text_deltas_and_finish_reason() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n\
             data: [DONE]\n\n",
        ))
        .mount(&server)
        .await;

    let events = collect_stream(&test_driver(&server, None), empty_request())
        .await
        .unwrap();

    assert_eq!(
        events,
        vec![
            LlmStreamEvent::MessageStart,
            LlmStreamEvent::TextDelta("Hel".to_string()),
            LlmStreamEvent::TextDelta("lo".to_string()),
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Length),
            },
        ]
    );
}

#[tokio::test]
async fn maps_tool_call_start_arguments_delta_and_end() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"path\\\":\"}}]},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Cargo.toml\\\"}\"}}]},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n\
             data: [DONE]\n\n",
        ))
        .mount(&server)
        .await;

    let events = collect_stream(&test_driver(&server, None), empty_request())
        .await
        .unwrap();

    assert_eq!(
        events,
        vec![
            LlmStreamEvent::MessageStart,
            LlmStreamEvent::ToolCallStart {
                id: "call-1".to_string(),
                name: "read_file".to_string(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "call-1".to_string(),
                delta: "{\"path\":".to_string(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "call-1".to_string(),
                delta: "\"Cargo.toml\"}".to_string(),
            },
            LlmStreamEvent::ToolCallEnd {
                id: "call-1".to_string(),
            },
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::ToolCalls),
            },
        ]
    );
}

#[tokio::test]
async fn maps_streaming_usage_from_final_chunk() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7,\"total_tokens\":18}}\n\n\
             data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
             data: [DONE]\n\n",
        ))
        .mount(&server)
        .await;

    let events = collect_stream(&test_driver(&server, None), empty_request())
        .await
        .unwrap();

    assert!(events.contains(&LlmStreamEvent::Usage(LlmUsage {
        input_tokens: Some(11),
        output_tokens: Some(7),
        total_tokens: Some(18),
    })));
}
