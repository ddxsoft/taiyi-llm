use bytes::Bytes;
use serde_json::json;
use taiyi_llm_adapters::{
    HttpClientConfig, HttpTransportPolicy, ImageInputPolicy, OpenAiResponsesDriver,
    OpenAiResponsesDriverConfig, SharedHttpClient,
};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmImageSource,
    LlmMessage, LlmRequest, LlmResponseFormat, LlmTool, LlmToolCall, LlmToolChoice,
    LlmToolParameterSchema, LlmUsageSource,
};
use wiremock::{
    matchers::{body_json, header, method, path},
    Mock, MockServer, ResponseTemplate,
};

fn base_driver(base_url: String) -> OpenAiResponsesDriver {
    OpenAiResponsesDriver::new(OpenAiResponsesDriverConfig {
        provider_id: "openai-responses".to_string(),
        base_url,
        model: "gpt-5".to_string(),
        api_key: Some("sk-responses-test-secret".to_string()),
        timeout_ms: 5_000,
        response_excerpt_chars: 256,
    })
}

#[tokio::test]
async fn complete_maps_instructions_text_format_verbosity_reasoning_and_usage() {
    let server = MockServer::start().await;
    let schema = json!({
        "type": "object",
        "properties": { "decision": { "type": "string" } },
        "required": ["decision"],
        "additionalProperties": false
    });

    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(header("authorization", "Bearer sk-responses-test-secret"))
        .and(body_json(json!({
            "model": "gpt-5",
            "instructions": "Be concise",
            "store": false,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "Approve?" }]
            }],
            "temperature": 0.25,
            "top_p": 0.5,
            "max_output_tokens": 256,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "decision_v1",
                    "schema": schema,
                    "strict": true
                },
                "verbosity": "low"
            },
            "reasoning": { "effort": "medium", "summary": "concise" },
            "prompt_cache_key": "agentos.decision.v1"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp_1",
            "status": "completed",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [
                        { "type": "summary_text", "text": "Checked policy." }
                    ]
                },
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [
                        { "type": "output_text", "text": "{\"decision\":\"allow\"}" }
                    ]
                }
            ],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 40,
                "total_tokens": 140,
                "input_tokens_details": { "cached_tokens": 60 },
                "output_tokens_details": { "reasoning_tokens": 15 }
            }
        })))
        .mount(&server)
        .await;

    let mut opts = serde_json::Map::new();
    opts.insert(
        "reasoning".to_string(),
        json!({ "effort": "medium", "summary": "concise" }),
    );
    opts.insert("verbosity".to_string(), json!("low"));
    opts.insert("prompt_cache_key".to_string(), json!("agentos.decision.v1"));

    let driver = base_driver(server.uri())
        .with_provider_options(opts)
        .expect("valid options");

    let req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("Approve?".into())],
    }])
    .with_system(vec![LlmContentBlock::Text("Be concise".into())])
    .with_temperature(0.25)
    .with_top_p(0.5)
    .with_max_tokens(256)
    .with_response_format(LlmResponseFormat::JsonSchema {
        name: "decision_v1".into(),
        schema,
        strict: true,
    });

    let resp = driver.complete(req).await.expect("complete should succeed");
    assert_eq!(resp.finish_reason, Some(LlmFinishReason::Stop));
    assert_eq!(
        resp.message.content,
        vec![
            LlmContentBlock::Thinking("Checked policy.".into()),
            LlmContentBlock::Text("{\"decision\":\"allow\"}".into()),
        ]
    );
    let usage = resp.usage.expect("usage should be present");
    assert_eq!(usage.input_tokens, Some(100));
    assert_eq!(usage.output_tokens, Some(40));
    assert_eq!(usage.total_tokens, Some(140));
    assert_eq!(usage.cached_input_tokens, Some(60));
    assert_eq!(usage.cache_creation_input_tokens, None);
    assert_eq!(usage.reasoning_tokens, Some(15));
    assert_eq!(usage.source, Some(LlmUsageSource::ProviderReported));
}

#[tokio::test]
async fn complete_maps_multi_turn_tools_and_function_call_output() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(body_json(json!({
            "model": "gpt-5",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{ "type": "input_text", "text": "Weather in Tokyo?" }]
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": "{\"city\":\"Tokyo\"}"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "{\"temp_c\":22}"
                }
            ],
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Lookup weather",
                "parameters": { "type": "object" }
            }],
            "tool_choice": { "type": "function", "name": "get_weather" }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "completed",
            "output": [{
                "type": "function_call",
                "id": "fc_99",
                "call_id": "call_2",
                "name": "get_weather",
                "arguments": "{\"city\":\"Osaka\"}"
            }]
        })))
        .mount(&server)
        .await;

    let driver = base_driver(server.uri()).with_store(None);
    let req = LlmRequest::new(vec![
        LlmMessage::User {
            content: vec![LlmContentBlock::Text("Weather in Tokyo?".into())],
        },
        LlmMessage::Assistant {
            content: Some(vec![LlmContentBlock::Thinking("hidden".into())]),
            tool_calls: vec![LlmToolCall {
                id: "call_1".into(),
                name: "get_weather".into(),
                arguments_json: json!({ "city": "Tokyo" }),
            }],
        },
        LlmMessage::Tool {
            tool_call_id: "call_1".into(),
            content: vec![LlmContentBlock::Text("{\"temp_c\":22}".into())],
        },
    ])
    .with_tools(vec![LlmTool {
        name: "get_weather".into(),
        description: Some("Lookup weather".into()),
        parameters: LlmToolParameterSchema {
            schema: json!({ "type": "object" }),
        },
    }])
    .with_tool_choice(LlmToolChoice::Tool {
        name: "get_weather".into(),
    });

    let resp = driver.complete(req).await.expect("tool call response");
    assert_eq!(resp.finish_reason, Some(LlmFinishReason::ToolCalls));
    assert_eq!(resp.message.tool_calls.len(), 1);
    assert_eq!(resp.message.tool_calls[0].id, "call_2");
    assert_eq!(resp.message.tool_calls[0].name, "get_weather");
    assert_eq!(
        resp.message.tool_calls[0].arguments_json,
        json!({ "city": "Osaka" })
    );
}

#[tokio::test]
async fn complete_encodes_multimodal_images_and_rejects_invalid_locations() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(body_json(json!({
            "model": "gpt-5",
            "store": false,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "describe" },
                    { "type": "input_image", "image_url": "data:image/png;base64,AQID" },
                    { "type": "input_image", "image_url": "https://example.test/a.jpg" }
                ]
            }]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{ "type": "output_text", "text": "seen" }]
            }]
        })))
        .mount(&server)
        .await;

    let driver = base_driver(server.uri()).with_image_input_policy(ImageInputPolicy::default());
    let req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![
            LlmContentBlock::Text("describe".into()),
            LlmContentBlock::Image {
                media_type: "IMAGE/PNG".into(),
                source: LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3])),
            },
            LlmContentBlock::Image {
                media_type: "image/jpeg".into(),
                source: LlmImageSource::Url("https://example.test/a.jpg".into()),
            },
        ],
    }]);
    let resp = driver.complete(req).await.expect("multimodal request");
    assert_eq!(
        resp.message.content,
        vec![LlmContentBlock::Text("seen".into())]
    );

    // Reject image in tool message
    let bad_req = LlmRequest::new(vec![LlmMessage::Tool {
        tool_call_id: "c1".into(),
        content: vec![LlmContentBlock::Image {
            media_type: "image/png".into(),
            source: LlmImageSource::Bytes(Bytes::from_static(&[1])),
        }],
    }]);
    assert!(matches!(
        driver.complete(bad_req).await,
        Err(LlmError::Unsupported { .. })
    ));
}

#[tokio::test]
async fn complete_handles_incomplete_refusal_failed_and_cancelled_statuses() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/incomplete/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "incomplete",
            "incomplete_details": { "reason": "max_output_tokens" },
            "output": [{
                "type": "message",
                "content": [{ "type": "output_text", "text": "cut off" }]
            }]
        })))
        .mount(&server)
        .await;

    let resp = base_driver(format!("{}/incomplete", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap();
    assert_eq!(resp.finish_reason, Some(LlmFinishReason::Length));

    Mock::given(method("POST"))
        .and(path("/refusal/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{ "type": "refusal", "refusal": "cannot help" }]
            }]
        })))
        .mount(&server)
        .await;

    let refusal_resp = base_driver(format!("{}/refusal", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap();
    assert_eq!(
        refusal_resp.finish_reason,
        Some(LlmFinishReason::ContentFilter)
    );

    Mock::given(method("POST"))
        .and(path("/failed/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "failed",
            "error": {
                "code": "rate_limit_exceeded",
                "message": "rate limit hit with sk-leaked-123"
            }
        })))
        .mount(&server)
        .await;

    let failed = base_driver(format!("{}/failed", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert_eq!(
        failed.failure_kind(),
        Some(&LlmFailureKind::RateLimited {
            retry_after_ms: None
        })
    );
    let excerpt = failed
        .as_provider()
        .and_then(|p| p.body_excerpt.as_deref())
        .unwrap_or("");
    assert!(!excerpt.contains("sk-leaked-123"), "{excerpt}");

    Mock::given(method("POST"))
        .and(path("/cancelled/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "cancelled",
            "output": []
        })))
        .mount(&server)
        .await;

    let cancelled = base_driver(format!("{}/cancelled", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert!(matches!(cancelled, LlmError::Cancelled { .. }));
}

#[tokio::test]
async fn fail_fast_rejects_stop_sequences_seed_and_invalid_provider_options() {
    let driver = base_driver("http://127.0.0.1:1".into());

    let stop_req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("hi".into())],
    }])
    .with_stop_sequences(vec!["END".into()]);
    assert!(matches!(
        driver.complete(stop_req).await,
        Err(LlmError::Unsupported { .. })
    ));

    let seed_req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("hi".into())],
    }])
    .with_seed(42);
    assert!(matches!(
        driver.complete(seed_req).await,
        Err(LlmError::Unsupported { .. })
    ));

    // Disallowed override keys
    for (k, v) in [
        ("model", json!("gpt-4o")),
        ("input", json!([])),
        ("stream", json!(true)),
        ("store", json!(true)),
        ("reasoning", json!({})),
        ("reasoning", json!({ "effort": "ultra" })),
        ("prompt_cache_key", json!("bad key with spaces")),
        ("max_tool_calls", json!(0)),
    ] {
        let mut opts = serde_json::Map::new();
        opts.insert(k.to_string(), v);
        assert!(
            matches!(
                driver.clone().with_provider_options(opts),
                Err(LlmError::Unsupported { .. })
            ),
            "expected unsupported for key={k}"
        );
    }

    assert!(matches!(
        driver.clone().with_stream_idle_timeout_ms(0),
        Err(LlmError::Unsupported { .. })
    ));

    // Debug must redact api_key
    let debug_str = format!("{driver:?}");
    assert!(!debug_str.contains("sk-responses-test-secret"));
    assert!(debug_str.contains("[REDACTED]"));
}

#[tokio::test]
async fn shared_http_client_and_transport_policy_limit_are_enforced() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            "{{\"status\":\"completed\",\"pad\":\"{}\"}}",
            "a".repeat(200)
        )))
        .mount(&server)
        .await;

    let shared = SharedHttpClient::new(HttpClientConfig::default()).unwrap();
    let driver = OpenAiResponsesDriver::with_http_client(
        OpenAiResponsesDriverConfig {
            provider_id: "openai-responses".into(),
            base_url: server.uri(),
            model: "gpt-5".into(),
            api_key: None,
            timeout_ms: 3_000,
            response_excerpt_chars: 128,
        },
        shared,
        HttpTransportPolicy {
            max_response_bytes: 32,
        },
    );

    let err = driver
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert_eq!(err.failure_kind(), Some(&LlmFailureKind::NonRetryable));
}

#[tokio::test]
async fn complete_maps_json_object_reasoning_refusal_unknown_status_and_tool_edge_cases() {
    let server = MockServer::start().await;

    // 1. JsonObject wire mapping + reasoning + refusal => ContentFilter
    Mock::given(method("POST"))
        .and(path("/json_refusal/responses"))
        .and(body_json(json!({
            "model": "gpt-5",
            "store": false,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "json" }]
            }],
            "text": { "format": { "type": "json_object" } }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "completed",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{ "type": "summary_text", "text": "Policy check" }]
                },
                {
                    "type": "message",
                    "content": [{ "type": "refusal", "refusal": "disallowed" }]
                }
            ]
        })))
        .mount(&server)
        .await;

    let refusal_resp = base_driver(format!("{}/json_refusal", server.uri()))
        .complete(
            LlmRequest::new(vec![LlmMessage::User {
                content: vec![LlmContentBlock::Text("json".into())],
            }])
            .with_response_format(LlmResponseFormat::JsonObject),
        )
        .await
        .unwrap();
    assert_eq!(
        refusal_resp.finish_reason,
        Some(LlmFinishReason::ContentFilter)
    );
    assert_eq!(
        refusal_resp.message.content,
        vec![LlmContentBlock::Thinking("Policy check".into())]
    );

    // 2. Non-terminal unknown status maps to Other(status)
    Mock::given(method("POST"))
        .and(path("/queued/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "queued",
            "output": []
        })))
        .mount(&server)
        .await;

    let queued = base_driver(format!("{}/queued", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap();
    assert_eq!(
        queued.finish_reason,
        Some(LlmFinishReason::Other("queued".into()))
    );

    // 3. function_call missing call_id falls back to id, empty arguments => {}
    Mock::given(method("POST"))
        .and(path("/fallback_id/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "completed",
            "output": [{
                "type": "function_call",
                "id": "fc_only_id",
                "name": "ping",
                "arguments": ""
            }]
        })))
        .mount(&server)
        .await;

    let fb = base_driver(format!("{}/fallback_id", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap();
    assert_eq!(fb.message.tool_calls[0].id, "fc_only_id");
    assert_eq!(fb.message.tool_calls[0].arguments_json, json!({}));

    // 4. Non-object arguments => SchemaMismatch
    Mock::given(method("POST"))
        .and(path("/bad_args/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "completed",
            "output": [{
                "type": "function_call",
                "call_id": "c1",
                "name": "ping",
                "arguments": "[1,2,3]"
            }]
        })))
        .mount(&server)
        .await;

    let bad_args = base_driver(format!("{}/bad_args", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert_eq!(
        bad_args.failure_kind(),
        Some(&LlmFailureKind::SchemaMismatch)
    );

    // 5. Client error in status=failed stays InvalidRequest (not Transient)
    Mock::given(method("POST"))
        .and(path("/invalid_client/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "failed",
            "error": { "code": "invalid_request_error", "message": "bad param" }
        })))
        .mount(&server)
        .await;

    let invalid = base_driver(format!("{}/invalid_client", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert_eq!(
        invalid.failure_kind(),
        Some(&LlmFailureKind::InvalidRequest)
    );

    // 6. HTTP 401 and HTTP 429 with Retry-After
    Mock::given(method("POST"))
        .and(path("/auth401/responses"))
        .respond_with(ResponseTemplate::new(401).set_body_string("bad auth"))
        .mount(&server)
        .await;
    let err401 = base_driver(format!("{}/auth401", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert_eq!(err401.failure_kind(), Some(&LlmFailureKind::AuthRejected));

    Mock::given(method("POST"))
        .and(path("/rl429/responses"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after", "4")
                .set_body_string("slow down"),
        )
        .mount(&server)
        .await;
    let err429 = base_driver(format!("{}/rl429", server.uri()))
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert_eq!(
        err429.failure_kind(),
        Some(&LlmFailureKind::RateLimited {
            retry_after_ms: Some(4_000),
        })
    );
}
