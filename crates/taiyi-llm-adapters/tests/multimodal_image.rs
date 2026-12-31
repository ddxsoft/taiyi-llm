use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::json;
use taiyi_llm_adapters::{
    AnthropicDriver, AnthropicDriverConfig, ImageInputPolicy, OpenAiCompatibleDriver,
    OpenAiCompatibleDriverConfig,
};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmImageSource, LlmMessage, LlmRequest,
    LlmRequestMetadata,
};
use wiremock::{
    matchers::{body_json, method, path},
    Mock, MockServer, ResponseTemplate,
};

fn base_request(messages: Vec<LlmMessage>) -> LlmRequest {
    LlmRequest {
        messages,
        system: None,
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
        ..Default::default()
    }
}

fn openai_driver(url: String) -> OpenAiCompatibleDriver {
    OpenAiCompatibleDriver::new(OpenAiCompatibleDriverConfig {
        provider_id: "test-openai".into(),
        base_url: url,
        model: "gpt-4o".into(),
        api_key: None,
        timeout_ms: 3_000,
        response_excerpt_chars: 256,
    })
}

fn anthropic_driver(url: String) -> AnthropicDriver {
    AnthropicDriver::new(AnthropicDriverConfig {
        provider_id: "test-anthropic".into(),
        base_url: url,
        model: "claude-3-7-sonnet".into(),
        api_key: None,
        anthropic_version: "2023-06-01".into(),
        timeout_ms: 3_000,
        response_excerpt_chars: 256,
    })
}

#[tokio::test]
async fn openai_encodes_user_bytes_and_url_images() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(json!({
            "model": "gpt-4o",
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AQID" } },
                    { "type": "image_url", "image_url": { "url": "https://example.test/a.jpg" } }
                ]
            }]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": { "role": "assistant", "content": "ok" },
                "finish_reason": "stop"
            }]
        })))
        .mount(&server)
        .await;

    let req = base_request(vec![LlmMessage::User {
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

    openai_driver(server.uri()).complete(req).await.unwrap();
}

#[tokio::test]
async fn anthropic_encodes_user_and_tool_images() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "claude-3-7-sonnet",
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "inspect" },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/webp",
                                "data": "AQID"
                            }
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.test/b.png"
                            }
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            { "type": "text", "text": "screenshot" },
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "BAU="
                                }
                            }
                        ]
                    }]
                }
            ]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "content": [{ "type": "text", "text": "seen" }],
            "stop_reason": "end_turn"
        })))
        .mount(&server)
        .await;

    let req = base_request(vec![
        LlmMessage::User {
            content: vec![
                LlmContentBlock::Text("inspect".into()),
                LlmContentBlock::Image {
                    media_type: "image/webp".into(),
                    source: LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3])),
                },
                LlmContentBlock::Image {
                    media_type: "image/png".into(),
                    source: LlmImageSource::Url("https://example.test/b.png".into()),
                },
            ],
        },
        LlmMessage::Tool {
            tool_call_id: "t1".into(),
            content: vec![
                LlmContentBlock::Text("screenshot".into()),
                LlmContentBlock::Image {
                    media_type: "image/png".into(),
                    source: LlmImageSource::Bytes(Bytes::from_static(&[4, 5])),
                },
            ],
        },
    ]);

    anthropic_driver(server.uri()).complete(req).await.unwrap();
}

#[tokio::test]
async fn rejects_invalid_mime_file_url_oversized_and_disallowed_roles_without_network() {
    let openai =
        openai_driver("http://127.0.0.1:1".into()).with_image_input_policy(ImageInputPolicy {
            max_image_bytes: 4,
            max_total_image_bytes: 6,
        });
    let anthropic =
        anthropic_driver("http://127.0.0.1:1".into()).with_image_input_policy(ImageInputPolicy {
            max_image_bytes: 4,
            max_total_image_bytes: 6,
        });

    let invalid_cases = vec![
        // Unsupported MIME
        base_request(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Image {
                media_type: "image/svg+xml".into(),
                source: LlmImageSource::Bytes(Bytes::from_static(b"svg")),
            }],
        }]),
        // file:// URL
        base_request(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Image {
                media_type: "image/png".into(),
                source: LlmImageSource::Url("file:///etc/passwd".into()),
            }],
        }]),
        // Single image > max_image_bytes (4)
        base_request(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Image {
                media_type: "image/png".into(),
                source: LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3, 4, 5])),
            }],
        }]),
        // Cumulative images > max_total_image_bytes (6)
        base_request(vec![LlmMessage::User {
            content: vec![
                LlmContentBlock::Image {
                    media_type: "image/png".into(),
                    source: LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3, 4])),
                },
                LlmContentBlock::Image {
                    media_type: "image/png".into(),
                    source: LlmImageSource::Bytes(Bytes::from_static(&[5, 6, 7])),
                },
            ],
        }]),
        // Assistant image
        base_request(vec![LlmMessage::Assistant {
            content: Some(vec![LlmContentBlock::Image {
                media_type: "image/png".into(),
                source: LlmImageSource::Bytes(Bytes::from_static(&[1])),
            }]),
            tool_calls: Vec::new(),
        }]),
    ];

    for req in invalid_cases {
        assert!(matches!(
            openai.complete(req.clone()).await,
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            openai.stream(req.clone()).next().await,
            Some(Err(LlmError::Unsupported { .. }))
        ));
        assert!(matches!(
            anthropic.complete(req.clone()).await,
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            anthropic.stream(req).next().await,
            Some(Err(LlmError::Unsupported { .. }))
        ));
    }

    // OpenAI Tool message image is also unsupported
    let tool_img_req = base_request(vec![LlmMessage::Tool {
        tool_call_id: "c1".into(),
        content: vec![LlmContentBlock::Image {
            media_type: "image/png".into(),
            source: LlmImageSource::Bytes(Bytes::from_static(&[1])),
        }],
    }]);
    assert!(matches!(
        openai.complete(tool_img_req).await,
        Err(LlmError::Unsupported { .. })
    ));
}

#[tokio::test]
async fn data_uri_enforces_mime_allowlist_base64_and_byte_budget_without_leaking_input() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": { "role": "assistant", "content": "ok" },
                "finish_reason": "stop"
            }]
        })))
        .mount(&server)
        .await;

    let policy = ImageInputPolicy {
        max_image_bytes: 4,
        max_total_image_bytes: 6,
    };
    let openai = openai_driver(server.uri()).with_image_input_policy(policy);
    let anthropic = anthropic_driver("http://127.0.0.1:1".into()).with_image_input_policy(policy);

    // Valid base64 data URI within 4 bytes (AQID = 3 bytes) succeeds on OpenAI
    let valid = base_request(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Image {
            media_type: "image/png".into(),
            source: LlmImageSource::Url("data:image/png;base64,AQID".into()),
        }],
    }]);
    openai.complete(valid.clone()).await.unwrap();
    // Anthropic rejects data: URI (expects Bytes or http(s) URL)
    assert!(matches!(
        anthropic.complete(valid).await,
        Err(LlmError::Unsupported { .. })
    ));

    // Invalid data URIs must be rejected on OpenAI
    for bad_uri in [
        "data:image/svg+xml,<svg/>",
        "data:image/svg+xml;base64,AQID",
        "data:image/png,not-base64",
        "data:image/png;base64,!!!invalid!!!",
        "data:image/png;base64,AQIDBAU=", // 5 bytes > max_image_bytes (4)
    ] {
        let req = base_request(vec![LlmMessage::User {
            content: vec![LlmContentBlock::Image {
                media_type: "image/png".into(),
                source: LlmImageSource::Url(bad_uri.into()),
            }],
        }]);
        let err = openai.complete(req).await.unwrap_err();
        assert!(matches!(err, LlmError::Unsupported { .. }), "uri={bad_uri}");
        assert!(!format!("{err:?}").contains("AQIDBAU="));
    }

    // Secret-like invalid media_type must NOT be echoed in error message
    let secret_mime_req = base_request(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Image {
            media_type: "sk-secret-media-type".into(),
            source: LlmImageSource::Bytes(Bytes::from_static(&[1])),
        }],
    }]);
    let err = openai.complete(secret_mime_req).await.unwrap_err();
    assert!(matches!(err, LlmError::Unsupported { .. }));
    assert!(!format!("{err:?}").contains("sk-secret-media-type"));
}

#[tokio::test]
async fn streaming_supports_valid_user_images_for_both_adapters() {
    let openai_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n\
             data: [DONE]\n\n",
        ))
        .mount(&openai_server)
        .await;

    let anthropic_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
        ))
        .mount(&anthropic_server)
        .await;

    let req = base_request(vec![LlmMessage::User {
        content: vec![
            LlmContentBlock::Text("look".into()),
            LlmContentBlock::Image {
                media_type: "image/png".into(),
                source: LlmImageSource::Bytes(Bytes::from_static(&[1, 2, 3])),
            },
        ],
    }]);

    let openai_events: Vec<_> = openai_driver(openai_server.uri())
        .stream(req.clone())
        .collect()
        .await;
    assert!(openai_events.iter().all(Result::is_ok), "{openai_events:?}");

    let anthropic_events: Vec<_> = anthropic_driver(anthropic_server.uri())
        .stream(req)
        .collect()
        .await;
    assert!(
        anthropic_events.iter().all(Result::is_ok),
        "{anthropic_events:?}"
    );
}
