use futures_util::StreamExt;
use taiyi_llm_adapters::{OpenAiCompatibleDriver, OpenAiCompatibleDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmRequestMetadata, LlmStreamEvent, LlmTool, LlmToolParameterSchema, LlmUsage, LlmUsageSource,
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
        ..Default::default()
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
        ..Default::default()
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
        source: Some(LlmUsageSource::ProviderReported),
        ..Default::default()
    })));
}

#[tokio::test]
async fn maps_streaming_http_error_without_leaking_secret() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("Retry-After", "2")
                .set_body_string(r#"{"error":"rate limited sk-test-secret"}"#),
        )
        .mount(&server)
        .await;

    let err = collect_stream(
        &test_driver(&server, Some("sk-test-secret")),
        empty_request(),
    )
    .await
    .unwrap_err();

    let LlmError::Provider(provider) = &err else {
        panic!("expected provider error");
    };

    assert_eq!(
        provider.kind,
        LlmFailureKind::RateLimited {
            retry_after_ms: Some(2_000),
        }
    );
    assert_eq!(provider.status, Some(429));
    assert!(!provider
        .body_excerpt
        .as_ref()
        .unwrap()
        .contains("sk-test-secret"));
    assert!(!format!("{err:?}").contains("sk-test-secret"));
    assert!(!format!("{err}").contains("sk-test-secret"));
}

#[tokio::test]
async fn maps_malformed_streaming_chunk_to_schema_mismatch() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n\
             data: {not-json sk-test-secret}\n\n",
        ))
        .mount(&server)
        .await;

    let err = collect_stream(&test_driver(&server, None), empty_request())
        .await
        .unwrap_err();

    let LlmError::Provider(provider) = &err else {
        panic!("expected provider error");
    };

    assert_eq!(provider.kind, LlmFailureKind::SchemaMismatch);
    assert!(!provider
        .body_excerpt
        .as_ref()
        .unwrap()
        .contains("sk-test-secret"));
}

#[tokio::test]
async fn maps_stream_without_done_or_message_end_to_transient_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n",
        ))
        .mount(&server)
        .await;

    let err = collect_stream(&test_driver(&server, None), empty_request())
        .await
        .unwrap_err();

    let LlmError::Provider(provider) = &err else {
        panic!("expected provider error");
    };

    assert_eq!(provider.kind, LlmFailureKind::Transient);
}

#[tokio::test]
async fn emits_trailing_usage_before_message_end_on_openai_wire_order() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
             data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":8,\"total_tokens\":20}}\n\n\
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
            LlmStreamEvent::TextDelta("done".to_string()),
            LlmStreamEvent::Usage(LlmUsage {
                input_tokens: Some(12),
                output_tokens: Some(8),
                total_tokens: Some(20),
                source: Some(LlmUsageSource::ProviderReported),
                ..Default::default()
            }),
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            },
        ]
    );
}

#[tokio::test]
async fn closes_open_tool_calls_when_stream_finishes_with_length() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]},\"finish_reason\":null}]}\n\n\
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
            LlmStreamEvent::ToolCallStart {
                id: "call-1".to_string(),
                name: "read_file".to_string(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "call-1".to_string(),
                delta: "{\"path\":".to_string(),
            },
            LlmStreamEvent::ToolCallEnd {
                id: "call-1".to_string(),
            },
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Length),
            },
        ]
    );
}

#[tokio::test]
async fn can_disable_stream_include_usage_option() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-test",
            "messages": [],
            "stream": true
        })))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n\
             data: [DONE]\n\n",
        ))
        .mount(&server)
        .await;

    let driver = test_driver(&server, None).with_stream_include_usage(false);
    let events = collect_stream(&driver, empty_request()).await.unwrap();
    assert_eq!(
        events,
        vec![
            LlmStreamEvent::MessageStart,
            LlmStreamEvent::TextDelta("ok".to_string()),
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            },
        ]
    );
}

#[tokio::test]
async fn maps_streaming_reasoning_content_to_thinking_delta() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan \"},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{\"reasoning\":\"step 2\"},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n\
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
            LlmStreamEvent::ThinkingDelta("plan ".to_string()),
            LlmStreamEvent::ThinkingDelta("step 2".to_string()),
            LlmStreamEvent::TextDelta("done".to_string()),
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            },
        ]
    );
}
