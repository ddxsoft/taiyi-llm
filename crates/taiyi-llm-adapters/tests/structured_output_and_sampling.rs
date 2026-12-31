use futures_util::StreamExt;
use taiyi_llm_adapters::{
    AnthropicDriver, AnthropicDriverConfig, OpenAiCompatibleDriver, OpenAiCompatibleDriverConfig,
};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmMessage, LlmRequest, LlmResponseFormat,
    LlmStreamEvent, LlmTool, LlmToolChoice, LlmToolParameterSchema, LlmUsage, LlmUsageSource,
};
use wiremock::{
    matchers::{body_json, method, path},
    Mock, MockServer, ResponseTemplate,
};

fn openai_driver(base_url: String) -> OpenAiCompatibleDriver {
    OpenAiCompatibleDriver::new(OpenAiCompatibleDriverConfig {
        provider_id: "openai".to_string(),
        base_url,
        model: "gpt-4o-mini".to_string(),
        api_key: None,
        timeout_ms: 5_000,
        response_excerpt_chars: 256,
    })
}

fn anthropic_driver(base_url: String) -> AnthropicDriver {
    AnthropicDriver::new(AnthropicDriverConfig {
        provider_id: "anthropic".to_string(),
        base_url,
        model: "claude-3-5-sonnet".to_string(),
        api_key: None,
        anthropic_version: "2023-06-01".to_string(),
        timeout_ms: 5_000,
        response_excerpt_chars: 256,
    })
}

fn sample_tool() -> LlmTool {
    LlmTool {
        name: "emit_decision".to_string(),
        description: Some("Emit structured decision".to_string()),
        parameters: LlmToolParameterSchema {
            schema: serde_json::json!({
                "type": "object",
                "properties": { "action": { "type": "string" } },
                "required": ["action"]
            }),
        },
    }
}

#[tokio::test]
async fn openai_maps_json_schema_tool_choice_sampling_and_detailed_usage() {
    let server = MockServer::start().await;
    let schema = serde_json::json!({
        "type": "object",
        "properties": { "action": { "type": "string" } },
        "required": ["action"],
        "additionalProperties": false
    });

    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "decide" }],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "emit_decision",
                    "description": "Emit structured decision",
                    "parameters": {
                        "type": "object",
                        "properties": { "action": { "type": "string" } },
                        "required": ["action"]
                    }
                }
            }],
            "tool_choice": {
                "type": "function",
                "function": { "name": "emit_decision" }
            },
            "temperature": 0.25,
            "top_p": 0.75,
            "max_tokens": 128,
            "stop": ["END", "STOP"],
            "seed": 42,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "decision_v1",
                    "schema": schema,
                    "strict": true
                }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "{\"action\":\"proceed\"}" },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 1_000,
                "completion_tokens": 400,
                "total_tokens": 1_400,
                "prompt_tokens_details": { "cached_tokens": 600 },
                "completion_tokens_details": { "reasoning_tokens": 150 }
            }
        })))
        .mount(&server)
        .await;

    let req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("decide".to_string())],
    }])
    .with_tools(vec![sample_tool()])
    .with_tool_choice(LlmToolChoice::Tool {
        name: "emit_decision".to_string(),
    })
    .with_response_format(LlmResponseFormat::JsonSchema {
        name: "decision_v1".to_string(),
        schema,
        strict: true,
    })
    .with_temperature(0.25)
    .with_top_p(0.75)
    .with_max_tokens(128)
    .with_stop_sequences(vec!["END".to_string(), "STOP".to_string()])
    .with_seed(42);

    let response = openai_driver(server.uri()).complete(req).await.unwrap();
    assert_eq!(
        response.usage,
        Some(LlmUsage {
            input_tokens: Some(1_000),
            output_tokens: Some(400),
            total_tokens: Some(1_400),
            cached_input_tokens: Some(600),
            cache_creation_input_tokens: None,
            reasoning_tokens: Some(150),
            source: Some(LlmUsageSource::ProviderReported),
        })
    );
}

#[tokio::test]
async fn openai_stream_parses_cached_and_reasoning_usage_details() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n\
             data: {\"choices\":[],\"usage\":{\"prompt_tokens\":500,\"completion_tokens\":200,\"total_tokens\":700,\"prompt_tokens_details\":{\"cached_tokens\":300},\"completion_tokens_details\":{\"reasoning_tokens\":80}}}\n\n\
             data: [DONE]\n\n",
        ))
        .mount(&server)
        .await;

    let events: Vec<_> = openai_driver(server.uri())
        .stream(LlmRequest::default())
        .collect()
        .await;
    assert!(events.iter().all(Result::is_ok), "{events:?}");
    let usage = events.into_iter().find_map(|item| match item.unwrap() {
        LlmStreamEvent::Usage(usage) => Some(usage),
        _ => None,
    });
    assert_eq!(
        usage,
        Some(LlmUsage {
            input_tokens: Some(500),
            output_tokens: Some(200),
            total_tokens: Some(700),
            cached_input_tokens: Some(300),
            cache_creation_input_tokens: None,
            reasoning_tokens: Some(80),
            source: Some(LlmUsageSource::ProviderReported),
        })
    );
}

#[tokio::test]
async fn anthropic_maps_tool_choice_sampling_and_normalizes_cache_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(serde_json::json!({
            "model": "claude-3-5-sonnet",
            "max_tokens": 256,
            "messages": [{
                "role": "user",
                "content": [{ "type": "text", "text": "call tool" }]
            }],
            "tools": [{
                "name": "emit_decision",
                "description": "Emit structured decision",
                "input_schema": {
                    "type": "object",
                    "properties": { "action": { "type": "string" } },
                    "required": ["action"]
                }
            }],
            "tool_choice": { "type": "any" },
            "temperature": 0.5,
            "top_p": 0.75,
            "stop_sequences": ["</done>"]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{ "type": "text", "text": "ok" }],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 200,
                "cache_read_input_tokens": 600,
                "cache_creation_input_tokens": 100,
                "output_tokens": 50
            }
        })))
        .mount(&server)
        .await;

    let req = LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text("call tool".to_string())],
    }])
    .with_tools(vec![sample_tool()])
    .with_tool_choice(LlmToolChoice::Required)
    .with_temperature(0.5)
    .with_top_p(0.75)
    .with_max_tokens(256)
    .with_stop_sequences(vec!["</done>".to_string()]);

    let response = anthropic_driver(server.uri()).complete(req).await.unwrap();
    // Normalized total input = 200 (non-cached) + 600 (cache_read) + 100 (cache_creation) = 900.
    assert_eq!(
        response.usage,
        Some(LlmUsage {
            input_tokens: Some(900),
            output_tokens: Some(50),
            total_tokens: Some(950),
            cached_input_tokens: Some(600),
            cache_creation_input_tokens: Some(100),
            reasoning_tokens: None,
            source: Some(LlmUsageSource::ProviderReported),
        })
    );
}

#[tokio::test]
async fn anthropic_stream_merges_cache_and_output_usage_across_events() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":400,\"cache_creation_input_tokens\":50,\"output_tokens\":0}}}\n\n\
             event: content_block_delta\n\
             data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":25}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
        ))
        .mount(&server)
        .await;

    let events: Vec<_> = anthropic_driver(server.uri())
        .stream(LlmRequest::default())
        .collect()
        .await;
    let usages: Vec<LlmUsage> = events
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            LlmStreamEvent::Usage(usage) => Some(usage),
            _ => None,
        })
        .collect();
    assert_eq!(usages.len(), 2);
    assert_eq!(
        usages[1],
        LlmUsage {
            input_tokens: Some(550),
            output_tokens: Some(25),
            total_tokens: Some(575),
            cached_input_tokens: Some(400),
            cache_creation_input_tokens: Some(50),
            reasoning_tokens: None,
            source: Some(LlmUsageSource::ProviderReported),
        }
    );
}

#[tokio::test]
async fn anthropic_rejects_seed_and_json_schema_before_network() {
    // Unreachable port: validation must fail before dialing.
    let driver = anthropic_driver("http://127.0.0.1:9".to_string());

    let seed_req = LlmRequest::default().with_seed(7);
    assert!(matches!(
        driver.complete(seed_req.clone()).await,
        Err(LlmError::Unsupported { .. })
    ));
    let stream_err = driver.stream(seed_req).next().await.unwrap();
    assert!(matches!(stream_err, Err(LlmError::Unsupported { .. })));

    let schema_req = LlmRequest::default().with_response_format(LlmResponseFormat::JsonSchema {
        name: "decision_v1".to_string(),
        schema: serde_json::json!({ "type": "object" }),
        strict: true,
    });
    assert!(matches!(
        driver.complete(schema_req.clone()).await,
        Err(LlmError::Unsupported { .. })
    ));
    let stream_err = driver.stream(schema_req).next().await.unwrap();
    assert!(matches!(stream_err, Err(LlmError::Unsupported { .. })));
}

#[tokio::test]
async fn both_adapters_omit_auto_or_none_tool_choice_when_tools_are_empty() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-4o-mini",
            "messages": []
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(serde_json::json!({
            "model": "claude-3-5-sonnet",
            "max_tokens": 1024,
            "messages": []
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{ "type": "text", "text": "ok" }],
            "stop_reason": "end_turn"
        })))
        .mount(&server)
        .await;

    for choice in [LlmToolChoice::Auto, LlmToolChoice::None] {
        let req = LlmRequest::default().with_tool_choice(choice);
        openai_driver(server.uri())
            .complete(req.clone())
            .await
            .unwrap();
        anthropic_driver(server.uri()).complete(req).await.unwrap();
    }
}

#[tokio::test]
async fn shared_request_validation_rejects_invalid_sampling_tool_choice_and_schema_before_network()
{
    let openai = openai_driver("http://127.0.0.1:9".to_string());
    let anthropic = anthropic_driver("http://127.0.0.1:9".to_string());

    let invalid_requests = vec![
        LlmRequest::default().with_temperature(-0.1),
        LlmRequest::default().with_temperature(f32::NAN),
        LlmRequest::default().with_temperature(f32::INFINITY),
        LlmRequest::default().with_top_p(-0.01),
        LlmRequest::default().with_top_p(1.01),
        LlmRequest::default().with_top_p(f32::NAN),
        LlmRequest::default().with_stop_sequences(vec!["".to_string()]),
        LlmRequest::default().with_stop_sequences(vec!["x".repeat(257)]),
        LlmRequest::default().with_stop_sequences((0..17).map(|i| format!("s{i}")).collect()),
        LlmRequest::default().with_tool_choice(LlmToolChoice::Required),
        LlmRequest::default()
            .with_tools(vec![sample_tool()])
            .with_tool_choice(LlmToolChoice::Tool {
                name: "undeclared_tool".to_string(),
            }),
        LlmRequest::default().with_response_format(LlmResponseFormat::JsonSchema {
            name: "invalid name!".to_string(),
            schema: serde_json::json!({ "type": "object" }),
            strict: true,
        }),
        LlmRequest::default().with_response_format(LlmResponseFormat::JsonSchema {
            name: "valid_name".to_string(),
            schema: serde_json::json!(["not-an-object"]),
            strict: true,
        }),
    ];

    for req in invalid_requests {
        assert!(matches!(
            openai.complete(req.clone()).await,
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            openai.stream(req.clone()).next().await.unwrap(),
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            anthropic.complete(req.clone()).await,
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            anthropic.stream(req).next().await.unwrap(),
            Err(LlmError::Unsupported { .. })
        ));
    }

    // Empty and >64-byte JsonSchema names fail fast on both complete and stream.
    for bad_name in ["".to_string(), "a".repeat(65)] {
        let req = LlmRequest::default().with_response_format(LlmResponseFormat::JsonSchema {
            name: bad_name,
            schema: serde_json::json!({ "type": "object" }),
            strict: false,
        });
        assert!(matches!(
            openai.complete(req.clone()).await,
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            openai.stream(req).next().await.unwrap(),
            Err(LlmError::Unsupported { .. })
        ));
    }

    // OpenAI rejects seed > i64::MAX before network on both complete and stream.
    let huge_seed = LlmRequest::default().with_seed((i64::MAX as u64) + 1);
    assert!(matches!(
        openai.complete(huge_seed.clone()).await,
        Err(LlmError::Unsupported { .. })
    ));
    assert!(matches!(
        openai.stream(huge_seed).next().await.unwrap(),
        Err(LlmError::Unsupported { .. })
    ));
}

#[tokio::test]
async fn both_adapters_map_all_four_tool_choice_variants_with_tools() {
    let openai_cases = [
        (LlmToolChoice::Auto, serde_json::json!("auto")),
        (LlmToolChoice::None, serde_json::json!("none")),
        (LlmToolChoice::Required, serde_json::json!("required")),
        (
            LlmToolChoice::Tool {
                name: "emit_decision".to_string(),
            },
            serde_json::json!({
                "type": "function",
                "function": { "name": "emit_decision" }
            }),
        ),
    ];

    for (choice, expected_choice) in openai_cases {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_json(serde_json::json!({
                "model": "gpt-4o-mini",
                "messages": [],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "emit_decision",
                        "description": "Emit structured decision",
                        "parameters": {
                            "type": "object",
                            "properties": { "action": { "type": "string" } },
                            "required": ["action"]
                        }
                    }
                }],
                "tool_choice": expected_choice,
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }]
            })))
            .mount(&server)
            .await;

        let req = LlmRequest::default()
            .with_tools(vec![sample_tool()])
            .with_tool_choice(choice);
        openai_driver(server.uri()).complete(req).await.unwrap();
    }

    let anthropic_cases = [
        (LlmToolChoice::Auto, serde_json::json!({ "type": "auto" })),
        (LlmToolChoice::None, serde_json::json!({ "type": "none" })),
        (
            LlmToolChoice::Required,
            serde_json::json!({ "type": "any" }),
        ),
        (
            LlmToolChoice::Tool {
                name: "emit_decision".to_string(),
            },
            serde_json::json!({ "type": "tool", "name": "emit_decision" }),
        ),
    ];

    for (choice, expected_choice) in anthropic_cases {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_json(serde_json::json!({
                "model": "claude-3-5-sonnet",
                "max_tokens": 1024,
                "messages": [],
                "tools": [{
                    "name": "emit_decision",
                    "description": "Emit structured decision",
                    "input_schema": {
                        "type": "object",
                        "properties": { "action": { "type": "string" } },
                        "required": ["action"]
                    }
                }],
                "tool_choice": expected_choice,
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "content": [{ "type": "text", "text": "ok" }],
                "stop_reason": "end_turn"
            })))
            .mount(&server)
            .await;

        let req = LlmRequest::default()
            .with_tools(vec![sample_tool()])
            .with_tool_choice(choice);
        anthropic_driver(server.uri()).complete(req).await.unwrap();
    }
}

#[tokio::test]
async fn openai_stream_maps_json_schema_boundary_name_empty_stops_and_whitespace_stop() {
    let server = MockServer::start().await;
    let exact_64 = "a".repeat(64);
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-4o-mini",
            "messages": [],
            "top_p": 1.0,
            "stop": ["\n"],
            "seed": i64::MAX as u64,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": exact_64,
                    "schema": { "type": "object" },
                    "strict": false
                }
            },
            "stream": true,
            "stream_options": { "include_usage": true }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"{}\"},\"finish_reason\":\"stop\"}]}\n\n\
             data: [DONE]\n\n",
        ))
        .mount(&server)
        .await;

    let req = LlmRequest::default()
        .with_top_p(1.0)
        .with_stop_sequences(vec!["\n".to_string()])
        .with_seed(i64::MAX as u64)
        .with_response_format(LlmResponseFormat::JsonSchema {
            name: exact_64,
            schema: serde_json::json!({ "type": "object" }),
            strict: false,
        });
    let events: Vec<_> = openai_driver(server.uri()).stream(req).collect().await;
    assert!(events.iter().all(Result::is_ok), "{events:?}");

    // Empty stop_sequences vec is omitted on wire for both adapters.
    let server_empty = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_json(serde_json::json!({
            "model": "gpt-4o-mini",
            "messages": []
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }]
        })))
        .mount(&server_empty)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(serde_json::json!({
            "model": "claude-3-5-sonnet",
            "max_tokens": 1024,
            "messages": []
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "content": [{ "type": "text", "text": "ok" }],
            "stop_reason": "end_turn"
        })))
        .mount(&server_empty)
        .await;

    let empty_stops_req = LlmRequest::default().with_stop_sequences(Vec::new());
    openai_driver(server_empty.uri())
        .complete(empty_stops_req.clone())
        .await
        .unwrap();
    anthropic_driver(server_empty.uri())
        .complete(empty_stops_req)
        .await
        .unwrap();
}

#[tokio::test]
async fn anthropic_stream_handles_multiple_message_deltas_and_missing_start_usage() {
    // 1. Multiple message_delta events: trailing usage-only delta with stop_reason=null must preserve
    // previous finish_reason and update cumulative usage without double-counting cache tokens.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":400,\"cache_creation_input_tokens\":50,\"output_tokens\":0}}}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":20}}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":400,\"output_tokens\":25}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
        ))
        .mount(&server)
        .await;

    let events: Vec<_> = anthropic_driver(server.uri())
        .stream(LlmRequest::default())
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let usages: Vec<LlmUsage> = events
        .iter()
        .filter_map(|ev| match ev {
            LlmStreamEvent::Usage(u) => Some(u.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(usages.len(), 3);
    assert_eq!(
        usages[2],
        LlmUsage {
            input_tokens: Some(550),
            output_tokens: Some(25),
            total_tokens: Some(575),
            cached_input_tokens: Some(400),
            cache_creation_input_tokens: Some(50),
            reasoning_tokens: None,
            source: Some(LlmUsageSource::ProviderReported),
        }
    );
    assert_eq!(
        events.last(),
        Some(&LlmStreamEvent::MessageEnd {
            finish_reason: Some(taiyi_llm_core::LlmFinishReason::Stop),
        })
    );

    // 2. Missing message_start.usage followed by output-only message_delta leaves input/total as None.
    let server2 = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "event: message_start\n\
             data: {\"type\":\"message_start\",\"message\":{}}\n\n\
             event: message_delta\n\
             data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n\n\
             event: message_stop\n\
             data: {\"type\":\"message_stop\"}\n\n",
        ))
        .mount(&server2)
        .await;

    let events2: Vec<_> = anthropic_driver(server2.uri())
        .stream(LlmRequest::default())
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert!(events2.contains(&LlmStreamEvent::Usage(LlmUsage {
        input_tokens: None,
        output_tokens: Some(9),
        total_tokens: None,
        cached_input_tokens: None,
        cache_creation_input_tokens: None,
        reasoning_tokens: None,
        source: Some(LlmUsageSource::ProviderReported),
    })));
}
