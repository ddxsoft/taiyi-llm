use futures_util::StreamExt;
use serde_json::json;
use taiyi_llm_adapters::*;
use taiyi_llm_core::*;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(url: String) -> OpenAiCompatibleDriverConfig {
    OpenAiCompatibleDriverConfig {
        provider_id: "p".into(),
        base_url: url,
        model: "m".into(),
        api_key: None,
        timeout_ms: 2000,
        response_excerpt_chars: 0,
    }
}
fn request() -> LlmRequest {
    LlmRequest {
        messages: vec![],
        system: None,
        tools: vec![],
        response_format: Some(LlmResponseFormat::JsonObject),
        temperature: None,
        max_tokens: Some(512),
        metadata: Default::default(),
        ..Default::default()
    }
}

#[tokio::test]
async fn allowlisted_options_reach_complete_and_stream_without_overriding_standard_fields() {
    for streaming in [false, true] {
        let server = MockServer::start().await;
        let response = if streaming {
            ResponseTemplate::new(200).set_body_string("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
        } else {
            ResponseTemplate::new(200).set_body_json(
                json!({"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}),
            )
        };
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(response)
            .mount(&server)
            .await;
        let driver = OpenAiCompatibleDriver::new(config(server.uri()))
            .with_provider_options(
                json!({"thinking":{"type":"disabled"},"reasoning_effort":"low"})
                    .as_object()
                    .unwrap()
                    .clone(),
            )
            .unwrap();
        if streaming {
            assert!(driver
                .stream(request())
                .collect::<Vec<_>>()
                .await
                .iter()
                .all(Result::is_ok));
        } else {
            driver.complete(request()).await.unwrap();
        }
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["thinking"]["type"], "disabled");
        assert_eq!(body["reasoning_effort"], "low");
        assert_eq!(body["max_tokens"], 512);
        assert_eq!(body["model"], "m");
        assert_eq!(body["response_format"]["type"], "json_object");
        assert_eq!(
            body.get("stream")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            streaming
        );
    }
}

#[test]
fn invalid_provider_options_are_rejected_without_echoing_values() {
    for value in [
        json!({"model":"PRIVATE_VALUE"}),
        json!({"max_tokens":99999}),
        json!({"stream":true}),
        json!({"messages":[]}),
        json!({"thinking":true}),
        json!({"thinking":{"type":"PRIVATE_VALUE"}}),
        json!({"thinking":{"type":"disabled","extra":true}}),
        json!({"reasoning_effort":null}),
        json!({"reasoning_effort":"PRIVATE_VALUE"}),
    ] {
        let error = OpenAiCompatibleDriver::new(config("http://127.0.0.1".into()))
            .with_provider_options(value.as_object().unwrap().clone())
            .unwrap_err();
        assert!(matches!(error, LlmError::Unsupported { .. }));
        assert!(!format!("{error:?}").contains("PRIVATE_VALUE"));
    }
}

#[tokio::test]
async fn explicit_policy_overrides_default_for_both_protocols_and_handles_zero() {
    for anthropic in [false, true] {
        for limit in [0, 32, 4096] {
            let server = MockServer::start().await;
            let body = if anthropic {
                json!({"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"})
            } else {
                json!({"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]})
            };
            Mock::given(wiremock::matchers::method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
                .mount(&server)
                .await;
            let policy = HttpTransportPolicy {
                max_response_bytes: limit,
            };
            let d: Box<dyn LlmDriver> = if anthropic {
                Box::new(AnthropicDriver::new_with_transport_policy(
                    AnthropicDriverConfig {
                        provider_id: "p".into(),
                        base_url: server.uri(),
                        model: "m".into(),
                        api_key: None,
                        anthropic_version: "2023-06-01".into(),
                        timeout_ms: 2000,
                        response_excerpt_chars: 0,
                    },
                    policy,
                ))
            } else {
                Box::new(OpenAiCompatibleDriver::new_with_transport_policy(
                    config(server.uri()),
                    policy,
                ))
            };
            let mut req = request();
            if anthropic {
                req.response_format = None;
            }
            let result = d.complete(req).await;
            assert_eq!(result.is_ok(), limit == 4096);
        }
    }
}
