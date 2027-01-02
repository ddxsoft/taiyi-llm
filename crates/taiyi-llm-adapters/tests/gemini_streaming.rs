use futures_util::StreamExt;
use taiyi_llm_adapters::{GeminiDriver, GeminiDriverConfig};
use taiyi_llm_core::{
    LlmContentBlock, LlmDriver, LlmFailureKind, LlmFinishReason, LlmMessage, LlmRequest,
    LlmStreamEvent, LlmUsageSource,
};
use wiremock::{
    matchers::{header, method, path, query_param, query_param_is_missing},
    Mock, MockServer, ResponseTemplate,
};

fn base_driver(base_url: String) -> GeminiDriver {
    GeminiDriver::new(GeminiDriverConfig {
        provider_id: "google-gemini".to_string(),
        base_url,
        model: "gemini-2.5-pro".to_string(),
        api_key: Some("AIzaSyGeminiStreamSecret".to_string()),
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
async fn stream_emits_thoughts_text_trailing_usage_and_clean_eof_message_end() {
    let server = MockServer::start().await;
    // Notice: chunk 2 has finishReason=STOP, chunk 3 carries the final usageMetadata with no trailing blank line
    let sse = concat!(
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Reasoning...\",\"thought\":true}]}}]}\n\n",
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello \"}]}}],\"usageMetadata\":{\"promptTokenCount\":100,\"candidatesTokenCount\":5,\"thoughtsTokenCount\":10}}\n\n",
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Gemini\"}]},\"finishReason\":\"STOP\"}]}\n\n",
        "data: {\"usageMetadata\":{\"promptTokenCount\":100,\"cachedContentTokenCount\":40,\"candidatesTokenCount\":20,\"thoughtsTokenCount\":30,\"totalTokenCount\":150}}"
    );

    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-pro:streamGenerateContent"))
        .and(query_param("alt", "sse"))
        .and(query_param_is_missing("key"))
        .and(header("x-goog-api-key", "AIzaSyGeminiStreamSecret"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let events: Vec<_> = base_driver(server.uri())
        .stream(user_request("say hi"))
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();

    assert_eq!(events.len(), 7, "events: {events:?}");
    assert_eq!(events[0], LlmStreamEvent::MessageStart);
    assert_eq!(
        events[1],
        LlmStreamEvent::ThinkingDelta("Reasoning...".into())
    );
    assert_eq!(events[2], LlmStreamEvent::TextDelta("Hello ".into()));
    assert!(matches!(events[3], LlmStreamEvent::Usage(_)));
    assert_eq!(events[4], LlmStreamEvent::TextDelta("Gemini".into()));
    match &events[5] {
        LlmStreamEvent::Usage(u) => {
            assert_eq!(u.input_tokens, Some(100));
            assert_eq!(u.cached_input_tokens, Some(40));
            assert_eq!(u.output_tokens, Some(50)); // 20 + 30
            assert_eq!(u.reasoning_tokens, Some(30));
            assert_eq!(u.total_tokens, Some(150));
            assert_eq!(u.source, Some(LlmUsageSource::ProviderReported));
        }
        other => panic!("expected final Usage, got {other:?}"),
    }
    assert_eq!(
        events[6],
        LlmStreamEvent::MessageEnd {
            finish_reason: Some(LlmFinishReason::Stop),
        }
    );
}

#[tokio::test]
async fn stream_emits_tool_call_triplet_and_promotes_stop_to_tool_calls() {
    let server = MockServer::start().await;
    let sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"lookup\",\"args\":{\"q\":\"rust\"}}}]},\"finishReason\":\"STOP\"}]}\n\n";

    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let events: Vec<_> = base_driver(server.uri())
        .stream(user_request("call tool"))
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
                id: "gemini_call_0".into(),
                name: "lookup".into(),
            },
            LlmStreamEvent::ToolCallArgumentsDelta {
                id: "gemini_call_0".into(),
                delta: "{\"q\":\"rust\"}".into(),
            },
            LlmStreamEvent::ToolCallEnd {
                id: "gemini_call_0".into(),
            },
            LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::ToolCalls),
            },
        ]
    );
}

#[tokio::test]
async fn stream_handles_prompt_block_inline_error_truncation_and_idle_timeout() {
    let server = MockServer::start().await;

    // 1. Prompt blocked in stream
    Mock::given(method("POST"))
        .and(path("/block/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"promptFeedback\":{\"blockReason\":\"SAFETY\"}}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let block_events: Vec<_> = base_driver(format!("{}/block", server.uri()))
        .stream(user_request("blocked"))
        .collect()
        .await;
    assert_eq!(
        block_events.last().unwrap().as_ref().unwrap(),
        &LlmStreamEvent::MessageEnd {
            finish_reason: Some(LlmFinishReason::ContentFilter),
        }
    );

    // 2. Inline JSON error frame with secret redaction
    Mock::given(method("POST"))
        .and(path("/err/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"error\":{\"code\":429,\"message\":\"Quota exceeded for AIzaSyInlineLeak\",\"status\":\"RESOURCE_EXHAUSTED\"}}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let err_events: Vec<_> = base_driver(format!("{}/err", server.uri()))
        .stream(user_request("err"))
        .collect()
        .await;
    let err = err_events.last().unwrap().as_ref().unwrap_err();
    assert_eq!(err.failure_kind(), Some(&LlmFailureKind::QuotaExceeded));
    let excerpt = err
        .as_provider()
        .and_then(|p| p.body_excerpt.as_deref())
        .unwrap_or("");
    assert!(!excerpt.contains("AIzaSyInlineLeak"), "{excerpt}");

    // 3. Truncated EOF without finishReason => Transient
    Mock::given(method("POST"))
        .and(path("/trunc/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"cut off\"}]}}]}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let trunc_events: Vec<_> = base_driver(format!("{}/trunc", server.uri()))
        .stream(user_request("trunc"))
        .collect()
        .await;
    assert_eq!(
        trunc_events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::Transient)
    );

    // 4. Stream idle timeout
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            let _ = socket.read(&mut buf).await;
            let chunk =
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]}}]}\n\n";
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

#[tokio::test]
async fn stream_handles_unspecified_finish_reason_malformed_fc_id_collision_and_byte_limit() {
    let server = MockServer::start().await;

    // 1. FINISH_REASON_UNSPECIFIED followed by EOF is treated as truncated (Transient)
    Mock::given(method("POST"))
        .and(path("/unspec/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"mid\"}]},\"finishReason\":\"FINISH_REASON_UNSPECIFIED\"}]}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let unspec_events: Vec<_> = base_driver(format!("{}/unspec", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    assert_eq!(
        unspec_events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::Transient)
    );

    // 2. Empty functionCall name and non-object args => SchemaMismatch
    Mock::given(method("POST"))
        .and(path("/emptyname/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"\",\"args\":{}}}]}}]}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let empty_name: Vec<_> = base_driver(format!("{}/emptyname", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    assert_eq!(
        empty_name
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::SchemaMismatch)
    );

    Mock::given(method("POST"))
        .and(path("/badargs/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"fn\",\"args\":\"not-obj\"}}]}}]}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let bad_args: Vec<_> = base_driver(format!("{}/badargs", server.uri()))
        .stream(user_request("go"))
        .collect()
        .await;
    assert_eq!(
        bad_args
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::SchemaMismatch)
    );

    // 3. Multiple tool calls mixing explicit and synthetic IDs avoid collision
    Mock::given(method("POST"))
        .and(path("/multifc/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"a\",\"args\":{}}},{\"functionCall\":{\"id\":\"gemini_call_0\",\"name\":\"b\",\"args\":{}}}]},\"finishReason\":\"STOP\"}]}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let multi_events: Vec<_> = base_driver(format!("{}/multifc", server.uri()))
        .stream(user_request("go"))
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let started_ids: Vec<String> = multi_events
        .iter()
        .filter_map(|e| match e {
            LlmStreamEvent::ToolCallStart { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(started_ids, vec!["gemini_call_1", "gemini_call_0"]);

    // 4. Streaming max_response_bytes limit
    Mock::given(method("POST"))
        .and(path("/limit/models/gemini-2.5-pro:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            format!(
                "data: {{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"{}\"}}]}},\"finishReason\":\"STOP\"}}]}}\n\n",
                "x".repeat(256)
            ),
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let limited = GeminiDriver::new_with_transport_policy(
        GeminiDriverConfig {
            provider_id: "google-gemini".into(),
            base_url: format!("{}/limit", server.uri()),
            model: "gemini-2.5-pro".into(),
            api_key: None,
            timeout_ms: 5_000,
            response_excerpt_chars: 128,
        },
        taiyi_llm_adapters::HttpTransportPolicy {
            max_response_bytes: 32,
        },
    );
    let lim_events: Vec<_> = limited.stream(user_request("go")).collect().await;
    assert_eq!(
        lim_events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .failure_kind(),
        Some(&LlmFailureKind::NonRetryable)
    );
}
