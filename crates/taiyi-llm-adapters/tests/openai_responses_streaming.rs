use futures_util::StreamExt;
use serde_json::json;
use taiyi_llm_adapters::{OpenAiResponsesDriver, OpenAiResponsesDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmStreamEvent, LlmUsageSource,
};
use wiremock::{
    matchers::{body_partial_json, method, path},
    Mock, MockServer, ResponseTemplate,
};

fn base_driver(base_url: String) -> OpenAiResponsesDriver {
    OpenAiResponsesDriver::new(OpenAiResponsesDriverConfig {
        provider_id: "openai-responses".to_string(),
        base_url,
        model: "gpt-5".to_string(),
        api_key: Some("sk-responses-stream-secret".to_string()),
        timeout_ms: 5_000,
        response_excerpt_chars: 256,
    })
}

fn user_request(text: &str) -> LlmRequest {
    LlmRequest::new(vec![LlmMessage::User {
        content: vec![LlmContentBlock::Text(text.to_string())],
    }])
}

#[tokio::test]
async fn stream_emits_reasoning_text_usage_and_message_end() {
    let server = MockServer::start().await;
    let sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n",
        "event: response.reasoning_summary_text.delta\n",
        "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"Thinking...\"}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello \"}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"world\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":50,\"output_tokens\":20,\"total_tokens\":70,\"input_tokens_details\":{\"cached_tokens\":10},\"output_tokens_details\":{\"reasoning_tokens\":8}}}}\n\n",
    );

    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(body_partial_json(json!({ "stream": true, "store": false })))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let events: Vec<_> = base_driver(server.uri())
        .stream(user_request("say hello"))
        .collect()
        .await;

    assert_eq!(events.len(), 6, "events: {events:?}");
    assert_eq!(events[0].as_ref().unwrap(), &LlmStreamEvent::MessageStart);
    assert_eq!(
        events[1].as_ref().unwrap(),
        &LlmStreamEvent::ThinkingDelta("Thinking...".into())
    );
    assert_eq!(
        events[2].as_ref().unwrap(),
        &LlmStreamEvent::TextDelta("Hello ".into())
    );
    assert_eq!(
        events[3].as_ref().unwrap(),
        &LlmStreamEvent::TextDelta("world".into())
    );
    match events[4].as_ref().unwrap() {
        LlmStreamEvent::Usage(usage) => {
            assert_eq!(usage.input_tokens, Some(50));
            assert_eq!(usage.output_tokens, Some(20));
            assert_eq!(usage.total_tokens, Some(70));
            assert_eq!(usage.cached_input_tokens, Some(10));
            assert_eq!(usage.reasoning_tokens, Some(8));
            assert_eq!(usage.source, Some(LlmUsageSource::ProviderReported));
        }
        other => panic!("expected Usage, got {other:?}"),
    }
    assert_eq!(
        events[5].as_ref().unwrap(),
        &LlmStreamEvent::MessageEnd {
            finish_reason: Some(LlmFinishReason::Stop),
        }
    );
}

#[tokio::test]
async fn stream_handles_chunked_and_unchunked_multiple_tool_calls() {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_2\"}}\n\n",
        // Tool 1: chunked argument deltas
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_a\",\"name\":\"lookup\"}}\n\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"{\\\"q\\\":\"}\n\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"\\\"rust\\\"}\"}\n\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"output_index\":0,\"arguments\":\"{\\\"q\\\":\\\"rust\\\"}\"}\n\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_a\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\\\"rust\\\"}\"}}\n\n",
        // Tool 2: no delta events, arguments delivered only in done
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_2\",\"call_id\":\"call_b\",\"name\":\"ping\"}}\n\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_2\",\"output_index\":1,\"arguments\":\"{\\\"host\\\":\\\"local\\\"}\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
    );

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let events: Vec<_> = base_driver(server.uri())
        .stream(user_request("run tools"))
        .collect()
        .await;

    assert_eq!(
        events.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
        vec![
            LlmStreamEvent::MessageStart,
            LlmStreamEvent::ToolCallStart {
                id: "call_a".into(),
                name: "lookup".into(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "call_a".into(),
                delta: "{\"q\":".into(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "call_a".into(),
                delta: "\"rust\"}".into(),
            },
            LlmStreamEvent::ToolCallEnd {
                id: "call_a".into(),
            },
            LlmStreamEvent::ToolCallStart {
                id: "call_b".into(),
                name: "ping".into(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "call_b".into(),
                delta: "{\"host\":\"local\"}".into(),
            },
            LlmStreamEvent::ToolCallEnd {
                id: "call_b".into(),
            },
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::ToolCalls),
            },
        ]
    );
}

#[tokio::test]
async fn stream_handles_incomplete_failed_cancelled_and_truncated_eof() {
    let server = MockServer::start().await;

    // 1. response.incomplete
    Mock::given(method("POST"))
        .and(path("/inc/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            concat!(
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"part\"}\n\n",
                "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n",
            ),
            "text/event-stream",
        ))
        .mount(&server)
        .await;

    let inc_events: Vec<_> = base_driver(format!("{}/inc", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    assert_eq!(
        inc_events.last().unwrap().as_ref().unwrap(),
        &LlmStreamEvent::MessageEnd {
            finish_reason: Some(LlmFinishReason::Length),
        }
    );

    // 2. response.failed with secret redaction
    Mock::given(method("POST"))
        .and(path("/fail/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"insufficient_quota\",\"message\":\"quota gone for sk-secret-xyz\"}}}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;

    let fail_events: Vec<_> = base_driver(format!("{}/fail", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    let err = fail_events.last().unwrap().as_ref().unwrap_err();
    assert_eq!(err.failure_kind(), Some(&LlmFailureKind::QuotaExceeded));
    let excerpt = err
        .as_provider()
        .and_then(|p| p.body_excerpt.as_deref())
        .unwrap_or("");
    assert!(!excerpt.contains("sk-secret-xyz"), "{excerpt}");

    // 3. response.cancelled
    Mock::given(method("POST"))
        .and(path("/cancel/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"type\":\"response.cancelled\",\"response\":{\"status\":\"cancelled\"}}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;

    let cancel_events: Vec<_> = base_driver(format!("{}/cancel", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    assert!(matches!(
        cancel_events.last().unwrap().as_ref().unwrap_err(),
        LlmError::Cancelled { .. }
    ));

    // 4. Truncated EOF without response.completed
    Mock::given(method("POST"))
        .and(path("/eof/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"cut\"}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;

    let eof_events: Vec<_> = base_driver(format!("{}/eof", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    assert_eq!(
        eof_events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::Transient)
    );
}

#[tokio::test]
async fn stream_empty_arg_tool_call_and_done_only_tool_call_do_not_duplicate() {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_3\"}}\n\n",
        // Tool 1: zero-arg call (arguments: "") with added -> arguments.done -> output_item.done
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_empty\",\"call_id\":\"call_empty\",\"name\":\"noop\"}}\n\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_empty\",\"output_index\":0,\"arguments\":\"\"}\n\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_empty\",\"call_id\":\"call_empty\",\"name\":\"noop\",\"arguments\":\"\"}}\n\n",
        // Tool 2: proxy skips output_item.added and sends only output_item.done
        "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_direct\",\"call_id\":\"call_direct\",\"name\":\"check\",\"arguments\":\"{\\\"ok\\\":true}\"}}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
    );

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let events: Vec<_> = base_driver(server.uri())
        .stream(user_request("tools"))
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();

    assert_eq!(
        events,
        vec![
            LlmStreamEvent::MessageStart,
            LlmStreamEvent::ToolCallStart {
                id: "call_empty".into(),
                name: "noop".into(),
            },
            LlmStreamEvent::ToolCallEnd {
                id: "call_empty".into(),
            },
            LlmStreamEvent::ToolCallStart {
                id: "call_direct".into(),
                name: "check".into(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "call_direct".into(),
                delta: "{\"ok\":true}".into(),
            },
            LlmStreamEvent::ToolCallEnd {
                id: "call_direct".into(),
            },
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::ToolCalls),
            },
        ]
    );
}

#[tokio::test]
async fn stream_handles_top_level_error_event_malformed_function_call_and_idle_timeout() {
    let server = MockServer::start().await;

    // 1. Top-level error event with secret redaction
    Mock::given(method("POST"))
        .and(path("/toperr/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"type\":\"error\",\"error\":{\"code\":\"invalid_request_error\",\"message\":\"bad key sk-top-err-999\"}}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;

    let err_events: Vec<_> = base_driver(format!("{}/toperr", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    let err = err_events.last().unwrap().as_ref().unwrap_err();
    assert_eq!(err.failure_kind(), Some(&LlmFailureKind::InvalidRequest));
    let excerpt = err
        .as_provider()
        .and_then(|p| p.body_excerpt.as_deref())
        .unwrap_or("");
    assert!(!excerpt.contains("sk-top-err-999"), "{excerpt}");

    // 2. Malformed function_call missing id/name => SchemaMismatch
    Mock::given(method("POST"))
        .and(path("/badfc/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\"}}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;

    let badfc_events: Vec<_> = base_driver(format!("{}/badfc", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    assert_eq!(
        badfc_events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::SchemaMismatch)
    );

    // 3. Stream idle timeout
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            let _ = socket.read(&mut buf).await;
            let chunk = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n";
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n",
                chunk.len(),
                chunk
            );
            let _ = socket.write_all(headers.as_bytes()).await;
            let _ = socket.flush().await;
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
    });

    let idle_driver = base_driver(format!("http://{addr}"))
        .with_stream_idle_timeout_ms(80)
        .unwrap();
    let idle_events: Vec<_> = idle_driver.stream(user_request("slow")).collect().await;
    server_task.abort();

    assert!(idle_events.len() >= 3, "events: {idle_events:?}");
    assert_eq!(
        idle_events[0].as_ref().unwrap(),
        &LlmStreamEvent::MessageStart
    );
    assert_eq!(
        idle_events[1].as_ref().unwrap(),
        &LlmStreamEvent::TextDelta("hi".into())
    );
    assert_eq!(
        idle_events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::Transient)
    );
}
