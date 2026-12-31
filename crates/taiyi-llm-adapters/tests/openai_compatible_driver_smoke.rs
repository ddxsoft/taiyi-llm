use taiyi_llm_adapters::{OpenAiCompatibleDriver, OpenAiCompatibleDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmRequestMetadata, LlmResponseFormat, LlmTool, LlmToolCall, LlmToolParameterSchema, LlmUsage,
};
use wiremock::{
    matchers::{body_json, method, path},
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

#[tokio::test]
async fn sends_json_object_response_format_for_json_decision_requests() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-test",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a decision model. Respond with a JSON object."
                },
                {
                    "role": "user",
                    "content": "Return a JSON decision for whether this task should proceed."
                }
            ],
            "temperature": 0.0,
            "max_tokens": 512,
            "response_format": { "type": "json_object" }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "{\"decision\":\"proceed\"}"
                },
                "finish_reason": "stop"
            }]
        })))
        .mount(&server)
        .await;

    let driver = test_driver(&server, None);
    let response = driver.complete(json_decision_request()).await.unwrap();

    assert_eq!(response.finish_reason, Some(LlmFinishReason::Stop));
}

#[tokio::test]
async fn maps_openai_tool_call_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":\"Cargo.toml\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        })))
        .mount(&server)
        .await;

    let driver = test_driver(&server, Some("sk-test-secret"));
    let response = driver.complete(empty_request()).await.unwrap();

    assert!(response.message.content.is_empty());
    assert_eq!(response.message.tool_calls[0].id, "call-1");
    assert_eq!(
        response.message.tool_calls[0].arguments_json["path"],
        "Cargo.toml"
    );
    assert_eq!(response.finish_reason, Some(LlmFinishReason::ToolCalls));
}

#[tokio::test]
async fn maps_null_content_with_tool_calls_to_empty_content_and_tool_calls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "lookup_project_status",
                            "arguments": "{\"project_id\":\"taiyi-llm\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap();

    assert!(response.message.content.is_empty());
    assert_eq!(response.message.tool_calls.len(), 1);
    assert_eq!(response.message.tool_calls[0].name, "lookup_project_status");
}

#[tokio::test]
async fn maps_empty_string_content_without_tool_calls_to_empty_content() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "" },
                "finish_reason": "stop"
            }]
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap();

    assert!(response.message.content.is_empty());
    assert!(response.message.tool_calls.is_empty());
    assert_eq!(response.finish_reason, Some(LlmFinishReason::Stop));
}

#[tokio::test]
async fn preserves_nested_tool_call_arguments_as_json_value() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call-lookup-1",
                        "type": "function",
                        "function": {
                            "name": "lookup_project_status",
                            "arguments": "{\"project_id\":\"taiyi-llm\",\"filters\":{\"milestones\":[\"v0.2.1\"],\"include_closed\":false}}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap();

    assert_eq!(response.message.tool_calls[0].id, "call-lookup-1");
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
}

#[tokio::test]
async fn serializes_assistant_tool_call_arguments_once_for_replay() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-test",
            "messages": [{
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call-lookup-1",
                    "type": "function",
                    "function": {
                        "name": "lookup_project_status",
                        "arguments": "{\"filters\":{\"include_closed\":false,\"milestones\":[\"v0.2.1\"]},\"project_id\":\"taiyi-llm\"}"
                    }
                }]
            }]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "done" },
                "finish_reason": "stop"
            }]
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(assistant_tool_call_replay_request())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, Some(LlmFinishReason::Stop));
}

#[tokio::test]
async fn maps_openai_usage_tokens_to_llm_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "done" },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18
            }
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap();

    assert_eq!(
        response.usage.unwrap(),
        LlmUsage {
            input_tokens: Some(11),
            output_tokens: Some(7),
            total_tokens: Some(18),
        }
    );
}

#[tokio::test]
async fn preserves_absent_openai_usage_fields_as_none() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "done" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 11 }
        })))
        .mount(&server)
        .await;

    let response = test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap();
    let usage = response.usage.unwrap();

    assert_eq!(usage.input_tokens, Some(11));
    assert_eq!(usage.output_tokens, None);
    assert_eq!(usage.total_tokens, None);
}

#[tokio::test]
async fn maps_openai_finish_reasons_to_provider_neutral_values() {
    assert_eq!(
        complete_with_finish_reason(Some("stop")).await,
        Some(LlmFinishReason::Stop)
    );
    assert_eq!(
        complete_with_finish_reason(Some("length")).await,
        Some(LlmFinishReason::Length)
    );
    assert_eq!(
        complete_with_finish_reason(Some("tool_calls")).await,
        Some(LlmFinishReason::ToolCalls)
    );
    assert_eq!(
        complete_with_finish_reason(Some("content_filter")).await,
        Some(LlmFinishReason::ContentFilter)
    );
    assert_eq!(
        complete_with_finish_reason(Some("provider_custom")).await,
        Some(LlmFinishReason::Other("provider_custom".to_string()))
    );
    assert_eq!(complete_with_finish_reason(None).await, None);
}

#[tokio::test]
async fn maps_openai_http_error_without_leaking_secret() {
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

    let driver = test_driver(&server, Some("sk-test-secret"));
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

    assert_eq!(
        *kind,
        LlmFailureKind::RateLimited {
            retry_after_ms: Some(2_000),
        }
    );
    assert_eq!(*status, Some(429));
    assert!(!body_excerpt.as_ref().unwrap().contains("sk-test-secret"));
    assert!(!format!("{err:?}").contains("sk-test-secret"));
    assert!(!format!("{err}").contains("sk-test-secret"));
}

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

async fn complete_with_finish_reason(reason: Option<&str>) -> Option<LlmFinishReason> {
    let server = MockServer::start().await;
    let mut choice = serde_json::json!({
        "message": { "role": "assistant", "content": "done" }
    });
    if let Some(reason) = reason {
        choice
            .as_object_mut()
            .unwrap()
            .insert("finish_reason".to_string(), serde_json::json!(reason));
    }
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [choice]
        })))
        .mount(&server)
        .await;

    test_driver(&server, None)
        .complete(empty_request())
        .await
        .unwrap()
        .finish_reason
}

fn json_decision_request() -> LlmRequest {
    LlmRequest {
        system: Some(vec![LlmContentBlock::Text(
            "You are a decision model. Respond with a JSON object.".to_string(),
        )]),
        messages: vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text(
                "Return a JSON decision for whether this task should proceed.".to_string(),
            )],
        }],
        tools: Vec::new(),
        response_format: Some(LlmResponseFormat::JsonObject),
        temperature: Some(0.0),
        max_tokens: Some(512),
        metadata: LlmRequestMetadata::default(),
    }
}

fn assistant_tool_call_replay_request() -> LlmRequest {
    LlmRequest {
        system: None,
        messages: vec![LlmMessage::Assistant {
            content: None,
            tool_calls: vec![LlmToolCall {
                id: "call-lookup-1".to_string(),
                name: "lookup_project_status".to_string(),
                arguments_json: serde_json::json!({
                    "filters": {
                        "include_closed": false,
                        "milestones": ["v0.2.1"]
                    },
                    "project_id": "taiyi-llm"
                }),
            }],
        }],
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
    }
}

#[tokio::test]
async fn omits_empty_tool_calls_from_assistant_message() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-test",
            "messages": [{
                "role": "assistant",
                "content": "plain reply"
            }]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "ok" },
                "finish_reason": "stop"
            }]
        })))
        .mount(&server)
        .await;

    let req = LlmRequest {
        messages: vec![LlmMessage::Assistant {
            content: Some(vec![LlmContentBlock::Text("plain reply".to_string())]),
            tool_calls: Vec::new(),
        }],
        ..empty_request()
    };

    let response = test_driver(&server, None).complete(req).await.unwrap();
    assert_eq!(response.finish_reason, Some(LlmFinishReason::Stop));
}

#[tokio::test]
async fn maps_openai_reasoning_content_and_reasoning_fallback_to_thinking_block() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "reasoning_content": "deep thought",
                    "content": "final answer"
                },
                "finish_reason": "stop"
            }]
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
            LlmContentBlock::Thinking("deep thought".to_string()),
            LlmContentBlock::Text("final answer".to_string()),
        ]
    );

    // Also verify `reasoning` fallback when `reasoning_content` is absent
    let fallback_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "reasoning": "fallback thought",
                    "content": "answer"
                },
                "finish_reason": "stop"
            }]
        })))
        .mount(&fallback_server)
        .await;

    let response = test_driver(&fallback_server, None)
        .complete(empty_request())
        .await
        .unwrap();
    assert_eq!(
        response.message.content,
        vec![
            LlmContentBlock::Thinking("fallback thought".to_string()),
            LlmContentBlock::Text("answer".to_string()),
        ]
    );
}
