use bytes::Bytes;
use serde_json::json;
use taiyi_llm_adapters::{
    GeminiDriver, GeminiDriverConfig, HttpClientConfig, HttpTransportPolicy, ImageInputPolicy,
    SharedHttpClient,
};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmImageSource,
    LlmMessage, LlmRequest, LlmResponseFormat, LlmTool, LlmToolCall, LlmToolChoice,
    LlmToolParameterSchema, LlmUsageSource,
};
use wiremock::{
    matchers::{body_json, header, method, path, query_param_is_missing},
    Mock, MockServer, ResponseTemplate,
};

fn base_driver(base_url: String, model: &str) -> GeminiDriver {
    GeminiDriver::new(GeminiDriverConfig {
        provider_id: "google-gemini".to_string(),
        base_url,
        model: model.to_string(),
        api_key: Some("AIzaSyGeminiTestSecret123".to_string()),
        timeout_ms: 5_000,
        response_excerpt_chars: 256,
    })
}

#[tokio::test]
async fn complete_uses_header_auth_normalizes_model_and_thinking_usage() {
    let server = MockServer::start().await;
    let schema = json!({
        "type": "object",
        "properties": { "decision": { "type": "string" } },
        "required": ["decision"],
        "additionalProperties": false
    });

    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-pro:generateContent"))
        .and(header("x-goog-api-key", "AIzaSyGeminiTestSecret123"))
        .and(query_param_is_missing("key"))
        .and(body_json(json!({
            "systemInstruction": {
                "parts": [{ "text": "Be precise" }]
            },
            "contents": [{
                "role": "user",
                "parts": [{ "text": "Decide" }]
            }],
            "generationConfig": {
                "temperature": 0.25,
                "topP": 0.5,
                "maxOutputTokens": 512,
                "stopSequences": ["END"],
                "seed": 42,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
                "thinkingConfig": {
                    "thinkingBudget": 1024,
                    "includeThoughts": true
                }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "Evaluating policy...", "thought": true },
                        { "text": "{\"decision\":\"allow\"}" }
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 120,
                "cachedContentTokenCount": 80,
                "candidatesTokenCount": 30,
                "thoughtsTokenCount": 50,
                "totalTokenCount": 200
            }
        })))
        .mount(&server)
        .await;

    let mut opts = serde_json::Map::new();
    opts.insert(
        "thinking_config".to_string(),
        json!({ "thinking_budget": 1024, "include_thoughts": true }),
    );

    // Passing "models/gemini-2.5-pro" must normalize cleanly to /models/gemini-2.5-pro:generateContent
    let driver = base_driver(server.uri(), "models/gemini-2.5-pro")
        .with_provider_options(opts)
        .expect("valid thinking_config");

    let req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("Decide".into())],
    }])
    .with_system(vec![LlmContentBlock::Text("Be precise".into())])
    .with_temperature(0.25)
    .with_top_p(0.5)
    .with_max_tokens(512)
    .with_stop_sequences(vec!["END".into()])
    .with_seed(42)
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
            LlmContentBlock::Thinking("Evaluating policy...".into()),
            LlmContentBlock::Text("{\"decision\":\"allow\"}".into()),
        ]
    );
    let usage = resp.usage.expect("usage should be present");
    assert_eq!(usage.input_tokens, Some(120));
    assert_eq!(usage.cached_input_tokens, Some(80));
    assert_eq!(usage.cache_creation_input_tokens, None);
    // Normalized: candidates (30) + thoughts (50) = 80 so reasoning_tokens <= output_tokens
    assert_eq!(usage.output_tokens, Some(80));
    assert_eq!(usage.reasoning_tokens, Some(50));
    assert_eq!(usage.total_tokens, Some(200));
    assert_eq!(usage.source, Some(LlmUsageSource::ProviderReported));
}

#[tokio::test]
async fn complete_merges_tool_results_synthesizes_call_ids_and_promotes_stop_to_tool_calls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-flash:generateContent"))
        .and(body_json(json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [{ "text": "Check weather and time" }]
                },
                {
                    "role": "model",
                    "parts": [
                        { "functionCall": { "id": "call_w", "name": "weather", "args": { "city": "Tokyo" } } },
                        { "functionCall": { "id": "call_t", "name": "clock", "args": { "tz": "UTC" } } }
                    ]
                },
                {
                    "role": "user",
                    "parts": [
                        { "functionResponse": { "id": "call_w", "name": "weather", "response": { "temp": 22 } } },
                        { "functionResponse": { "id": "call_t", "name": "clock", "response": { "output": "12:00Z" } } }
                    ]
                }
            ],
            "tools": [{
                "functionDeclarations": [{
                    "name": "weather",
                    "description": "Weather lookup",
                    "parametersJsonSchema": { "type": "object" }
                }]
            }],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": ["weather"]
                }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "functionCall": { "name": "weather", "args": { "city": "Osaka" } } },
                        { "functionCall": { "name": "weather" } }
                    ]
                },
                "finishReason": "STOP"
            }]
        })))
        .mount(&server)
        .await;

    let driver = base_driver(server.uri(), "gemini-2.5-flash");
    let req = LlmRequest::new(vec![
        LlmMessage::User {
            content: vec![LlmContentBlock::Text("Check weather and time".into())],
        },
        LlmMessage::Assistant {
            content: None,
            tool_calls: vec![
                LlmToolCall {
                    id: "call_w".into(),
                    name: "weather".into(),
                    arguments_json: json!({ "city": "Tokyo" }),
                },
                LlmToolCall {
                    id: "call_t".into(),
                    name: "clock".into(),
                    arguments_json: json!({ "tz": "UTC" }),
                },
            ],
        },
        LlmMessage::Tool {
            tool_call_id: "call_w".into(),
            content: vec![LlmContentBlock::Text("{\"temp\":22}".into())],
        },
        LlmMessage::Tool {
            tool_call_id: "call_t".into(),
            content: vec![LlmContentBlock::Text("12:00Z".into())],
        },
    ])
    .with_tools(vec![LlmTool {
        name: "weather".into(),
        description: Some("Weather lookup".into()),
        parameters: LlmToolParameterSchema {
            schema: json!({ "type": "object" }),
        },
    }])
    .with_tool_choice(LlmToolChoice::Tool {
        name: "weather".into(),
    });

    let resp = driver.complete(req).await.expect("tool call response");
    assert_eq!(resp.finish_reason, Some(LlmFinishReason::ToolCalls));
    assert_eq!(resp.message.tool_calls.len(), 2);
    assert_eq!(resp.message.tool_calls[0].id, "gemini_call_0");
    assert_eq!(
        resp.message.tool_calls[0].arguments_json,
        json!({ "city": "Osaka" })
    );
    assert_eq!(resp.message.tool_calls[1].id, "gemini_call_1");
    assert_eq!(resp.message.tool_calls[1].arguments_json, json!({}));

    // Orphan tool message without matching prior assistant tool_call must fail-fast
    let orphan_req = LlmRequest::new(vec![LlmMessage::Tool {
        tool_call_id: "unknown_id".into(),
        content: vec![LlmContentBlock::Text("ok".into())],
    }]);
    assert!(matches!(
        driver.complete(orphan_req).await,
        Err(LlmError::Unsupported { .. })
    ));
}

#[tokio::test]
async fn complete_encodes_inline_images_and_rejects_remote_urls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-flash:generateContent"))
        .and(body_json(json!({
            "contents": [{
                "role": "user",
                "parts": [
                    { "text": "describe" },
                    { "inlineData": { "mimeType": "image/png", "data": "AQID" } },
                    { "inlineData": { "mimeType": "image/jpeg", "data": "BAUG" } }
                ]
            }]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": { "parts": [{ "text": "two images" }] },
                "finishReason": "STOP"
            }]
        })))
        .mount(&server)
        .await;

    let driver = base_driver(server.uri(), "gemini-2.5-flash")
        .with_image_input_policy(ImageInputPolicy::default());
    let req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![
            LlmContentBlock::Text("describe".into()),
            LlmContentBlock::Image {
                media_type: "IMAGE/PNG".into(),
                source: LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3])),
            },
            LlmContentBlock::Image {
                media_type: "image/jpeg".into(),
                source: LlmImageSource::Url("data:image/jpeg;base64,BAUG".into()),
            },
        ],
    }]);
    let resp = driver.complete(req).await.expect("inline images");
    assert_eq!(
        resp.message.content,
        vec![LlmContentBlock::Text("two images".into())]
    );

    let remote_req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Image {
            media_type: "image/png".into(),
            source: LlmImageSource::Url("https://example.test/a.png".into()),
        }],
    }]);
    assert!(matches!(
        driver.complete(remote_req).await,
        Err(LlmError::Unsupported { .. })
    ));
}

#[tokio::test]
async fn complete_handles_prompt_block_json_object_and_error_classification() {
    let server = MockServer::start().await;

    // 1. promptFeedback.blockReason with no candidates => ContentFilter
    Mock::given(method("POST"))
        .and(path("/blocked/models/gemini-2.5-flash:generateContent"))
        .and(body_json(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }],
            "generationConfig": { "responseMimeType": "application/json" }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "promptFeedback": { "blockReason": "SAFETY" }
        })))
        .mount(&server)
        .await;

    let blocked = base_driver(format!("{}/blocked", server.uri()), "gemini-2.5-flash")
        .complete(
            LlmRequest::new(vec![LlmMessage::User {
                content: vec![LlmContentBlock::Text("hi".into())],
            }])
            .with_response_format(LlmResponseFormat::JsonObject),
        )
        .await
        .unwrap();
    assert_eq!(blocked.finish_reason, Some(LlmFinishReason::ContentFilter));
    assert!(blocked.message.content.is_empty());

    // 2. HTTP 429 RESOURCE_EXHAUSTED (rate limited) with secret redaction
    Mock::given(method("POST"))
        .and(path("/rl/models/gemini-2.5-flash:generateContent"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after", "3")
                .set_body_json(json!({
                    "error": {
                        "code": 429,
                        "message": "Rate limit hit for AIzaSyLeakedKey999",
                        "status": "RESOURCE_EXHAUSTED"
                    }
                })),
        )
        .mount(&server)
        .await;

    let rl_err = base_driver(format!("{}/rl", server.uri()), "gemini-2.5-flash")
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert_eq!(
        rl_err.failure_kind(),
        Some(&LlmFailureKind::RateLimited {
            retry_after_ms: Some(3_000)
        })
    );
    let excerpt = rl_err
        .as_provider()
        .and_then(|p| p.body_excerpt.as_deref())
        .unwrap_or("");
    assert!(!excerpt.contains("AIzaSyLeakedKey999"), "{excerpt}");

    // 3. HTTP 400 context overflow
    Mock::given(method("POST"))
        .and(path("/ctx/models/gemini-2.5-flash:generateContent"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "error": {
                "code": 400,
                "message": "The input token count exceeds the maximum number of tokens allowed",
                "status": "INVALID_ARGUMENT"
            }
        })))
        .mount(&server)
        .await;

    let ctx_err = base_driver(format!("{}/ctx", server.uri()), "gemini-2.5-flash")
        .complete(LlmRequest::new(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Text("hi".into())],
        }]))
        .await
        .unwrap_err();
    assert_eq!(
        ctx_err.failure_kind(),
        Some(&LlmFailureKind::ContextOverflow)
    );
}

#[tokio::test]
async fn fail_fast_validates_model_injection_seed_stops_options_and_debug_redaction() {
    for bad_model in [
        "",
        "../secret",
        "gemini?key=leak",
        "gemini#frag",
        "models/a/b",
        "gemini 2.5",
    ] {
        let driver = base_driver("http://127.0.0.1:1".into(), bad_model);
        let err = driver
            .complete(LlmRequest::new(vec![LlmMessage::User {
                content: vec![LlmContentBlock::Text("hi".into())],
            }]))
            .await
            .unwrap_err();
        assert!(
            matches!(err, LlmError::Unsupported { .. }),
            "expected Unsupported for bad model {bad_model:?}, got {err:?}"
        );
    }

    let driver = base_driver("http://127.0.0.1:1".into(), "gemini-2.5-pro");

    // Empty messages
    assert!(matches!(
        driver.complete(LlmRequest::new(vec![])).await,
        Err(LlmError::Unsupported { .. })
    ));

    // seed > i32::MAX
    let big_seed = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("hi".into())],
    }])
    .with_seed(i32::MAX as u64 + 1);
    assert!(matches!(
        driver.complete(big_seed).await,
        Err(LlmError::Unsupported { .. })
    ));

    // > 5 stop sequences
    let too_many_stops = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("hi".into())],
    }])
    .with_stop_sequences(vec![
        "1".into(),
        "2".into(),
        "3".into(),
        "4".into(),
        "5".into(),
        "6".into(),
    ]);
    assert!(matches!(
        driver.complete(too_many_stops).await,
        Err(LlmError::Unsupported { .. })
    ));

    // Invalid provider options
    for (k, v) in [
        ("contents", json!([])),
        ("thinking_config", json!({})),
        ("thinking_config", json!({ "thinking_budget": -2 })),
        ("thinking_config", json!({ "thinking_level": "extreme" })),
    ] {
        let mut opts = serde_json::Map::new();
        opts.insert(k.to_string(), v);
        assert!(matches!(
            driver.clone().with_provider_options(opts),
            Err(LlmError::Unsupported { .. })
        ));
    }

    // Debug must redact api_key
    let debug_str = format!("{driver:?}");
    assert!(!debug_str.contains("AIzaSyGeminiTestSecret123"));
    assert!(debug_str.contains("[REDACTED]"));
}

#[tokio::test]
async fn shared_http_client_and_transport_policy_limit_are_enforced() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-flash:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            "{{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"{}\"}}]}}}}]}}",
            "a".repeat(200)
        )))
        .mount(&server)
        .await;

    let shared = SharedHttpClient::new(HttpClientConfig::default()).unwrap();
    let driver = GeminiDriver::with_http_client(
        GeminiDriverConfig {
            provider_id: "google-gemini".into(),
            base_url: server.uri(),
            model: "gemini-2.5-flash".into(),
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
async fn edge_cases_model_bounds_empty_turns_thinking_level_id_collision_and_schema_errors() {
    let server = MockServer::start().await;

    // 1. Model edge rejections: ".", "models/.", "models/", 129-char model
    let too_long = "a".repeat(129);
    for bad_model in [".", "models/.", "models/", too_long.as_str()] {
        let driver = base_driver("http://127.0.0.1:1".into(), bad_model);
        assert!(matches!(
            driver
                .complete(LlmRequest::new(vec![LlmMessage::User {
                    content: vec![LlmContentBlock::Text("hi".into())],
                }]))
                .await,
            Err(LlmError::Unsupported { .. })
        ));
    }

    // 2. stream_idle_timeout_ms == 0, empty User content, thinking-only Assistant only
    let local = base_driver("http://127.0.0.1:1".into(), "gemini-2.5-pro");
    assert!(matches!(
        local.clone().with_stream_idle_timeout_ms(0),
        Err(LlmError::Unsupported { .. })
    ));
    assert!(matches!(
        local
            .complete(LlmRequest::new(vec![LlmMessage::User { content: vec![] }]))
            .await,
        Err(LlmError::Unsupported { .. })
    ));
    assert!(matches!(
        local
            .complete(LlmRequest::new(vec![LlmMessage::Assistant {
                content: Some(vec![LlmContentBlock::Thinking("only thought".into())]),
                tool_calls: vec![],
            }]))
            .await,
        Err(LlmError::Unsupported { .. })
    ));

    // 3. thinking_level + skipping thinking-only assistant turn + explicit/synthetic ID collision avoidance
    Mock::given(method("POST"))
        .and(path("/level/models/gemini-2.5-pro:generateContent"))
        .and(body_json(json!({
            "contents": [{
                "role": "user",
                "parts": [{ "text": "go" }]
            }],
            "generationConfig": {
                "thinkingConfig": {
                    "thinkingLevel": "high"
                }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "parts": [
                        { "functionCall": { "id": "gemini_call_0", "name": "a", "args": {} } },
                        { "functionCall": { "name": "b", "args": {} } }
                    ]
                },
                "finishReason": "STOP"
            }]
        })))
        .mount(&server)
        .await;

    let mut opts = serde_json::Map::new();
    opts.insert(
        "thinking_config".to_string(),
        json!({ "thinking_level": "high" }),
    );
    let resp = base_driver(format!("{}/level", server.uri()), "gemini-2.5-pro")
        .with_provider_options(opts)
        .unwrap()
        .complete(LlmRequest::new(vec![
            LlmMessage::Assistant {
                content: Some(vec![LlmContentBlock::Thinking("skipped".into())]),
                tool_calls: vec![],
            },
            LlmMessage::User {
                content: vec![LlmContentBlock::Text("go".into())],
            },
        ]))
        .await
        .unwrap();
    assert_eq!(resp.message.tool_calls[0].id, "gemini_call_0");
    assert_eq!(resp.message.tool_calls[1].id, "gemini_call_1");

    // 4. Empty functionCall name => SchemaMismatch; non-object args => SchemaMismatch
    Mock::given(method("POST"))
        .and(path("/emptyname/models/gemini-2.5-pro:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": { "parts": [{ "functionCall": { "name": "  ", "args": {} } }] },
                "finishReason": "STOP"
            }]
        })))
        .mount(&server)
        .await;
    assert_eq!(
        base_driver(format!("{}/emptyname", server.uri()), "gemini-2.5-pro")
            .complete(LlmRequest::new(vec![LlmMessage::User {
                content: vec![LlmContentBlock::Text("go".into())],
            }]))
            .await
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::SchemaMismatch)
    );

    Mock::given(method("POST"))
        .and(path("/badargs/models/gemini-2.5-pro:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": { "parts": [{ "functionCall": { "name": "fn", "args": [1, 2] } }] },
                "finishReason": "STOP"
            }]
        })))
        .mount(&server)
        .await;
    assert_eq!(
        base_driver(format!("{}/badargs", server.uri()), "gemini-2.5-pro")
            .complete(LlmRequest::new(vec![LlmMessage::User {
                content: vec![LlmContentBlock::Text("go".into())],
            }]))
            .await
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::SchemaMismatch)
    );

    // 5. Embedded error without numeric code uses gRPC status (UNAUTHENTICATED => AuthRejected)
    Mock::given(method("POST"))
        .and(path("/unauth/models/gemini-2.5-pro:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "error": { "status": "UNAUTHENTICATED", "message": "invalid credentials" }
        })))
        .mount(&server)
        .await;
    assert_eq!(
        base_driver(format!("{}/unauth", server.uri()), "gemini-2.5-pro")
            .complete(LlmRequest::new(vec![LlmMessage::User {
                content: vec![LlmContentBlock::Text("go".into())],
            }]))
            .await
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::AuthRejected)
    );
}
