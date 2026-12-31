use taiyi_llm_adapters::{AnthropicDriver, AnthropicDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmRequestMetadata, LlmTool, LlmToolParameterSchema,
};
use wiremock::{
    matchers::{body_json, method, path},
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
async fn maps_anthropic_tool_use_with_nested_arguments_and_text() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [
                { "type": "text", "text": "I need to check the project status." },
                {
                    "type": "tool_use",
                    "id": "toolu_lookup_1",
                    "name": "lookup_project_status",
                    "input": {
                        "project_id": "taiyi-llm",
                        "filters": {
                            "milestones": ["v0.2.1"],
                            "include_closed": false
                        }
                    }
                }
            ],
            "stop_reason": "tool_use",
            "usage": { "input_tokens": 42, "output_tokens": 9 }
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap();

    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text(
            "I need to check the project status.".to_string()
        )]
    );
    assert_eq!(response.message.tool_calls.len(), 1);
    assert_eq!(response.message.tool_calls[0].id, "toolu_lookup_1");
    assert_eq!(response.message.tool_calls[0].name, "lookup_project_status");
    assert_eq!(
        response.message.tool_calls[0].arguments_json,
        serde_json::json!({
            "project_id": "taiyi-llm",
            "filters": {
                "milestones": ["v0.2.1"],
                "include_closed": false
            }
        })
    );
    assert_eq!(response.finish_reason, Some(LlmFinishReason::ToolCalls));
}

#[tokio::test]
async fn sends_anthropic_tool_use_replay_and_tool_result_blocks() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(serde_json::json!({
            "model": "claude-test",
            "messages": [
                {
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": "toolu_lookup_1",
                        "name": "lookup_project_status",
                        "input": {
                            "project_id": "taiyi-llm",
                            "filters": {
                                "milestones": ["v0.2.1"],
                                "include_closed": false
                            }
                        }
                    }]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_lookup_1",
                        "content": "v0.2.1 M2 complete; M3 planned."
                    }]
                }
            ],
            "max_tokens": 1024
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{ "type": "text", "text": "ack" }],
            "stop_reason": "end_turn"
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(anthropic_tool_result_round_trip_request())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, Some(LlmFinishReason::Stop));
}

#[tokio::test]
async fn maps_anthropic_stop_reasons_to_shared_finish_reasons() {
    let cases = [
        (Some("end_turn"), Some(LlmFinishReason::Stop)),
        (Some("stop_sequence"), Some(LlmFinishReason::Stop)),
        (Some("max_tokens"), Some(LlmFinishReason::Length)),
        (Some("tool_use"), Some(LlmFinishReason::ToolCalls)),
        (
            Some("model_context_window_exceeded"),
            Some(LlmFinishReason::Other(
                "model_context_window_exceeded".to_string(),
            )),
        ),
        (None, None),
    ];

    for (provider_reason, expected) in cases {
        assert_eq!(
            complete_with_anthropic_stop_reason(provider_reason).await,
            expected
        );
    }
}

#[tokio::test]
async fn maps_anthropic_usage_tokens_to_llm_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{ "type": "text", "text": "done" }],
            "usage": { "input_tokens": 11, "output_tokens": 7 }
        })))
        .mount(&server)
        .await;

    let usage = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap()
        .usage
        .unwrap();

    assert_eq!(usage.input_tokens, Some(11));
    assert_eq!(usage.output_tokens, Some(7));
    assert_eq!(usage.total_tokens, Some(18));
}

#[tokio::test]
async fn preserves_absent_anthropic_usage_fields_as_none() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{ "type": "text", "text": "done" }],
            "usage": { "input_tokens": 11 }
        })))
        .mount(&server)
        .await;

    let usage = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap()
        .usage
        .unwrap();

    assert_eq!(usage.input_tokens, Some(11));
    assert_eq!(usage.output_tokens, None);
    assert_eq!(usage.total_tokens, None);
}

#[tokio::test]
async fn maps_invalid_anthropic_tool_use_payload_to_non_retryable_provider_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{
                "type": "tool_use",
                "id": "toolu_bad_1",
                "name": "lookup_project_status",
                "input": "not-an-object"
            }],
            "stop_reason": "tool_use"
        })))
        .mount(&server)
        .await;

    let err = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap_err();

    let LlmError::Provider {
        kind,
        status,
        body_excerpt,
        ..
    } = &err
    else {
        panic!("expected provider error");
    };

    assert_eq!(*kind, LlmFailureKind::NonRetryable);
    assert_eq!(*status, Some(200));
    assert!(body_excerpt.as_ref().unwrap().contains("tool_use"));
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

fn anthropic_tool_result_round_trip_request() -> LlmRequest {
    LlmRequest {
        messages: vec![
            LlmMessage::Assistant {
                content: None,
                tool_calls: vec![taiyi_llm_core::LlmToolCall {
                    id: "toolu_lookup_1".to_string(),
                    name: "lookup_project_status".to_string(),
                    arguments_json: serde_json::json!({
                        "project_id": "taiyi-llm",
                        "filters": {
                            "milestones": ["v0.2.1"],
                            "include_closed": false
                        }
                    }),
                }],
            },
            LlmMessage::Tool {
                tool_call_id: "toolu_lookup_1".to_string(),
                content: vec![LlmContentBlock::Text(
                    "v0.2.1 M2 complete; M3 planned.".to_string(),
                )],
            },
        ],
        system: None,
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
    }
}

async fn complete_with_anthropic_stop_reason(reason: Option<&str>) -> Option<LlmFinishReason> {
    let server = MockServer::start().await;
    let mut body = serde_json::json!({
        "content": [{ "type": "text", "text": "done" }]
    });
    if let Some(reason) = reason {
        body.as_object_mut()
            .unwrap()
            .insert("stop_reason".to_string(), serde_json::json!(reason));
    }

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(&server)
        .await;

    test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap()
        .finish_reason
}

#[tokio::test]
async fn merges_consecutive_tool_messages_into_single_user_message() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(serde_json::json!({
            "model": "claude-test",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        { "type": "tool_use", "id": "toolu_1", "name": "a", "input": {} },
                        { "type": "tool_use", "id": "toolu_2", "name": "b", "input": {} }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_1", "content": "res-1" },
                        { "type": "tool_result", "tool_use_id": "toolu_2", "content": "res-2" }
                    ]
                }
            ],
            "max_tokens": 1024
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{ "type": "text", "text": "merged ok" }],
            "stop_reason": "end_turn"
        })))
        .mount(&server)
        .await;

    let req = LlmRequest {
        messages: vec![
            LlmMessage::Assistant {
                content: None,
                tool_calls: vec![
                    taiyi_llm_core::LlmToolCall {
                        id: "toolu_1".to_string(),
                        name: "a".to_string(),
                        arguments_json: serde_json::json!({}),
                    },
                    taiyi_llm_core::LlmToolCall {
                        id: "toolu_2".to_string(),
                        name: "b".to_string(),
                        arguments_json: serde_json::json!({}),
                    },
                ],
            },
            LlmMessage::Tool {
                tool_call_id: "toolu_1".to_string(),
                content: vec![LlmContentBlock::Text("res-1".to_string())],
            },
            LlmMessage::Tool {
                tool_call_id: "toolu_2".to_string(),
                content: vec![LlmContentBlock::Text("res-2".to_string())],
            },
        ],
        ..empty_request()
    };

    let response = test_driver(&server, None).complete(req).await.unwrap();
    assert_eq!(
        response.message.content,
        vec![LlmContentBlock::Text("merged ok".to_string())]
    );
}

#[tokio::test]
async fn maps_anthropic_thinking_and_redacted_thinking_blocks() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [
                { "type": "thinking", "thinking": "step 1" },
                { "type": "redacted_thinking", "data": "opaque" },
                { "type": "text", "text": "final answer" }
            ],
            "stop_reason": "end_turn"
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap();

    assert_eq!(
        response.message.content,
        vec![
            LlmContentBlock::Thinking("step 1".to_string()),
            LlmContentBlock::Text("final answer".to_string()),
        ]
    );
}

#[tokio::test]
async fn rejects_json_object_response_format_without_network() {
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

    let err = driver.complete(req).await.unwrap_err();
    assert!(matches!(err, LlmError::Unsupported { .. }));
}
