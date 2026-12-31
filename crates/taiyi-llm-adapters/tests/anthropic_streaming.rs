use futures_util::StreamExt;
use taiyi_llm_adapters::{AnthropicDriver, AnthropicDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmRequestMetadata, LlmStreamEvent, LlmTool, LlmToolParameterSchema, LlmUsage, LlmUsageSource,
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
        ..Default::default()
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

#[tokio::test]
async fn sends_anthropic_streaming_message_shape() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(serde_json::json!({
            "model": "claude-test",
            "messages": [
                { "role": "user", "content": [{ "type": "text", "text": "hello" }] }
            ],
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }],
            "max_tokens": 128,
            "stream": true
        })))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-test\",\"stop_reason\":null,\"usage\":{\"input_tokens\":4,\"output_tokens\":0}}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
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
        max_tokens: Some(128),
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
            LlmStreamEvent::Usage(LlmUsage {
                input_tokens: Some(4),
                output_tokens: Some(0),
                total_tokens: Some(4),
                source: Some(LlmUsageSource::ProviderReported),
                ..Default::default()
            }),
            LlmStreamEvent::MessageEnd {
                finish_reason: None,
            },
        ]
    );
}

#[tokio::test]
async fn maps_anthropic_text_deltas_and_stop_reason() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-test\",\"stop_reason\":null,\"usage\":{\"input_tokens\":3,\"output_tokens\":0}}}\n\n\
             event: content_block_start\n\
             data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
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
            LlmStreamEvent::Usage(LlmUsage {
                input_tokens: Some(3),
                output_tokens: Some(0),
                total_tokens: Some(3),
                source: Some(LlmUsageSource::ProviderReported),
                ..Default::default()
            }),
            LlmStreamEvent::TextDelta("Hel".to_string()),
            LlmStreamEvent::TextDelta("lo".to_string()),
            LlmStreamEvent::Usage(LlmUsage {
                input_tokens: Some(3),
                output_tokens: Some(2),
                total_tokens: Some(5),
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
async fn maps_anthropic_tool_use_input_delta_and_end() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-test\",\"stop_reason\":null,\"usage\":{\"input_tokens\":9,\"output_tokens\":0}}}\n\n\
             event: content_block_start\n\
             data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read_file\",\"input\":{}}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\"}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"Cargo.toml\\\"}\"}}\n\n\
             event: content_block_stop\n\
             data: {\"type\":\"content_block_stop\",\"index\":1}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":5}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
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
            LlmStreamEvent::Usage(LlmUsage {
                input_tokens: Some(9),
                output_tokens: Some(0),
                total_tokens: Some(9),
                source: Some(LlmUsageSource::ProviderReported),
                ..Default::default()
            }),
            LlmStreamEvent::ToolCallStart {
                id: "toolu_1".to_string(),
                name: "read_file".to_string(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "toolu_1".to_string(),
                delta: "{\"path\":".to_string(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "toolu_1".to_string(),
                delta: "\"Cargo.toml\"}".to_string(),
            },
            LlmStreamEvent::ToolCallEnd {
                id: "toolu_1".to_string(),
            },
            LlmStreamEvent::Usage(LlmUsage {
                input_tokens: Some(9),
                output_tokens: Some(5),
                total_tokens: Some(14),
                source: Some(LlmUsageSource::ProviderReported),
                ..Default::default()
            }),
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::ToolCalls),
            },
        ]
    );
}

#[tokio::test]
async fn maps_anthropic_streaming_usage_updates() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":11,\"output_tokens\":0}}}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":7}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
        ))
        .mount(&server)
        .await;

    let events = collect_stream(&test_driver(&server, None), empty_request())
        .await
        .unwrap();

    assert!(events.contains(&LlmStreamEvent::Usage(LlmUsage {
        input_tokens: Some(11),
        output_tokens: Some(0),
        total_tokens: Some(11),
        source: Some(LlmUsageSource::ProviderReported),
        ..Default::default()
    })));
    assert!(events.contains(&LlmStreamEvent::Usage(LlmUsage {
        input_tokens: Some(11),
        output_tokens: Some(7),
        total_tokens: Some(18),
        source: Some(LlmUsageSource::ProviderReported),
        ..Default::default()
    })));
    assert!(events.contains(&LlmStreamEvent::MessageEnd {
        finish_reason: Some(LlmFinishReason::Length),
    }));
}

#[tokio::test]
async fn maps_anthropic_streaming_error_event_without_leaking_secret() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: error\n\
             data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"overloaded sk-ant-test-secret\"}}\n\n",
        ))
        .mount(&server)
        .await;

    let err = collect_stream(
        &test_driver(&server, Some("sk-ant-test-secret")),
        empty_request(),
    )
    .await
    .unwrap_err();

    let LlmError::Provider(provider) = &err else {
        panic!("expected provider error");
    };

    assert_eq!(provider.kind, LlmFailureKind::ProviderOverloaded);
    assert!(!provider
        .body_excerpt
        .as_ref()
        .unwrap()
        .contains("sk-ant-test-secret"));
    assert!(!format!("{err:?}").contains("sk-ant-test-secret"));
    assert!(!format!("{err}").contains("sk-ant-test-secret"));
}

#[tokio::test]
async fn maps_anthropic_streaming_http_error_without_leaking_secret() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(401)
                .set_body_string(r#"{"error":"rejected sk-ant-test-secret"}"#),
        )
        .mount(&server)
        .await;

    let err = collect_stream(
        &test_driver(&server, Some("sk-ant-test-secret")),
        empty_request(),
    )
    .await
    .unwrap_err();

    let LlmError::Provider(provider) = &err else {
        panic!("expected provider error");
    };

    assert_eq!(provider.kind, LlmFailureKind::AuthRejected);
    assert_eq!(provider.status, Some(401));
    assert!(!provider
        .body_excerpt
        .as_ref()
        .unwrap()
        .contains("sk-ant-test-secret"));
}

#[tokio::test]
async fn maps_malformed_anthropic_stream_event_to_schema_mismatch() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n\
             event: content_block_delta\n\
             data: {not-json sk-ant-test-secret}\n\n",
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
        .contains("sk-ant-test-secret"));
}

#[tokio::test]
async fn maps_anthropic_stream_without_message_stop_to_transient_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n",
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
async fn maps_anthropic_thinking_deltas_and_signature_deltas() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n\
             event: content_block_start\n\
             data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"plan\"}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig\"}}\n\n\
             event: content_block_stop\n\
             data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
             event: content_block_start\n\
             data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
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
            LlmStreamEvent::Usage(LlmUsage {
                input_tokens: Some(5),
                output_tokens: Some(0),
                total_tokens: Some(5),
                source: Some(LlmUsageSource::ProviderReported),
                ..Default::default()
            }),
            LlmStreamEvent::ThinkingDelta("plan".to_string()),
            LlmStreamEvent::TextDelta("ok".to_string()),
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            },
        ]
    );
}

#[tokio::test]
async fn rejects_streaming_json_object_response_format_without_network() {
    let driver = AnthropicDriver::new(AnthropicDriverConfig {
        provider_id: "test-anthropic".to_string(),
        base_url: "http://127.0.0.1:1".to_string(),
        model: "claude-test".to_string(),
        api_key: None,
        anthropic_version: "2023-06-01".to_string(),
        timeout_ms: 500,
        response_excerpt_chars: 512,
    });
    let mut req = empty_request();
    req.response_format = Some(taiyi_llm_core::LlmResponseFormat::JsonObject);

    let err = collect_stream(&driver, req).await.unwrap_err();
    assert!(matches!(err, LlmError::Unsupported { .. }));
}
