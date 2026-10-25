use futures_util::StreamExt;
use std::{
    io::{Read, Write},
    net::TcpListener,
    sync::mpsc,
    time::Duration,
};
use taiyi_llm_adapters::*;
use taiyi_llm_core::*;

fn request() -> LlmRequest {
    LlmRequest {
        messages: vec![],
        system: None,
        tools: vec![],
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: Default::default(),
    }
}
fn driver(anthropic: bool, url: String, timeout: u64) -> Box<dyn LlmDriver> {
    if anthropic {
        Box::new(AnthropicDriver::new(AnthropicDriverConfig {
            provider_id: "p".into(),
            model: "m".into(),
            base_url: url,
            api_key: Some("sk-secret".into()),
            anthropic_version: "2023-06-01".into(),
            timeout_ms: timeout,
            response_excerpt_chars: 1024,
        }))
    } else {
        Box::new(OpenAiCompatibleDriver::new(OpenAiCompatibleDriverConfig {
            provider_id: "p".into(),
            model: "m".into(),
            base_url: url,
            api_key: Some("sk-secret".into()),
            timeout_ms: timeout,
            response_excerpt_chars: 1024,
        }))
    }
}
// The final frame cannot be sent until the consumer has seen the first event.
fn server(first: Vec<u8>, rest: Vec<u8>, gated: bool) -> (String, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut request = vec![];
        let mut buf = [0; 4096];
        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
            let n = socket.read(&mut buf).unwrap();
            if n == 0 {
                return;
            }
            request.extend_from_slice(&buf[..n]);
        }
        let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
        for bytes in first.chunks(1) {
            if write!(socket, "{:x}\r\n", bytes.len()).is_err() {
                return;
            }
            if socket.write_all(bytes).is_err() {
                return;
            }
            if socket.write_all(b"\r\n").is_err() {
                return;
            }
        }
        if gated && rx.recv_timeout(Duration::from_secs(3)).is_err() {
            return;
        }
        if !rest.is_empty() {
            let _ = write!(socket, "{:x}\r\n", rest.len());
            let _ = socket.write_all(&rest);
            let _ = socket.write_all(b"\r\n");
        }
        let _ = socket.write_all(b"0\r\n\r\n");
    });
    (url, tx)
}
fn frames(anthropic: bool) -> (String, String) {
    if anthropic {
        (
        "data: {\"type\":\"ping\"}\r\n\r\ndata: {\"type\":\"future_event\"}\r\n\r\ndata: {\"type\":\"message_start\",\r\ndata: \"message\":{}}\r\n\r\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"你好\"}}\r\n\r\n".into(),
        "data: {\"type\":\"message_stop\"}\n\n".into())
    } else {
        (
            "data: {\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\r\n\r\n".into(),
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                .into(),
        )
    }
}

#[tokio::test]
async fn adapters_deliver_before_final_frame_with_fragmented_utf8() {
    for anthropic in [false, true] {
        let (first, rest) = frames(anthropic);
        let (url, release) = server(first.into_bytes(), rest.into_bytes(), true);
        let mut stream = driver(anthropic, url, 5000).stream(request());
        let event = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("buffered until EOF")
            .unwrap()
            .unwrap();
        assert_eq!(event, LlmStreamEvent::MessageStart);
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            LlmStreamEvent::TextDelta("你好".into())
        );
        release.send(()).unwrap();
        let tail: Vec<_> = stream.collect().await;
        assert!(tail.iter().all(Result::is_ok), "{tail:?}");
        assert!(tail
            .iter()
            .any(|e| matches!(e, Ok(LlmStreamEvent::MessageEnd { .. }))));
    }
}

#[tokio::test]
async fn terminal_marker_does_not_wait_for_connection_close() {
    for anthropic in [false, true] {
        let (a, b) = frames(anthropic);
        let (url, _release) = server((a + &b).into_bytes(), vec![], true);
        let events = tokio::time::timeout(
            Duration::from_secs(2),
            driver(anthropic, url, 5000)
                .stream(request())
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
        assert!(events.iter().all(Result::is_ok));
    }
}

#[tokio::test]
async fn dropping_stream_closes_transport() {
    for anthropic in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (closed_tx, closed_rx) = tokio::sync::oneshot::channel();
        let (first, _) = frames(anthropic);
        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut buf = [0; 8192];
            let n = socket.read(&mut buf).unwrap();
            let headers = String::from_utf8_lossy(&buf[..n]);
            let length = headers
                .lines()
                .find_map(|l| {
                    l.to_ascii_lowercase()
                        .strip_prefix("content-length:")
                        .map(|v| v.trim().parse::<usize>().unwrap())
                })
                .unwrap_or(0);
            let end = buf[..n].windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
            let mut remaining = length.saturating_sub(n - end);
            while remaining > 0 {
                let n = socket.read(&mut buf).unwrap();
                remaining -= n;
            }
            write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n", first.len(), first).unwrap();
            let closed = matches!(socket.read(&mut buf), Ok(0));
            let _ = closed_tx.send(closed);
        });
        let mut stream = driver(anthropic, url, 5000).stream(request());
        stream.next().await.unwrap().unwrap();
        drop(stream);
        assert!(tokio::time::timeout(Duration::from_secs(4), closed_rx)
            .await
            .unwrap()
            .unwrap());
    }
}

#[tokio::test]
async fn truncated_and_malformed_known_events_fail() {
    for anthropic in [false, true] {
        let (first, _) = frames(anthropic);
        let (url, _) = server(first.into_bytes(), vec![], false);
        let events: Vec<_> = driver(anthropic, url, 5000)
            .stream(request())
            .collect()
            .await;
        assert!(matches!(
            events.last(),
            Some(Err(LlmError::Provider {
                kind: LlmFailureKind::Transient,
                ..
            }))
        ));
    }
    let (url, _) = server(
        b"data: {\"type\":\"content_block_delta\"}\n\n".to_vec(),
        vec![],
        false,
    );
    let events: Vec<_> = driver(true, url, 5000).stream(request()).collect().await;
    assert!(events.iter().any(|e| matches!(
        e,
        Err(LlmError::Provider {
            kind: LlmFailureKind::SchemaMismatch,
            ..
        })
    )));
}

#[tokio::test]
async fn pre_cancel_and_images_fail_without_network() {
    for anthropic in [false, true] {
        let d = driver(anthropic, "http://127.0.0.1:1".into(), 500);
        let mut req = request();
        req.metadata.cancellation = Some(LlmCancellation { reason: None });
        assert!(matches!(
            d.complete(req.clone()).await,
            Err(LlmError::Cancelled { .. })
        ));
        assert!(matches!(
            d.stream(req).next().await,
            Some(Err(LlmError::Cancelled { .. }))
        ));
        let mut req = request();
        req.messages.push(LlmMessage::User {
            content: vec![LlmContentBlock::Image {
                media_type: "image/png".into(),
                source: LlmImageSource::Url("https://example.test/x.png".into()),
            }],
        });
        assert!(matches!(
            d.complete(req.clone()).await,
            Err(LlmError::Unsupported { .. })
        ));
        assert!(matches!(
            d.stream(req).next().await,
            Some(Err(LlmError::Unsupported { .. }))
        ));
    }
}

#[tokio::test]
async fn timeout_override_can_extend_or_shorten_complete_and_stream() {
    use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};
    for anthropic in [false, true] {
        for streaming in [false, true] {
            for extend in [false, true] {
                let server = MockServer::start().await;
                let body = if streaming {
                    let (a, b) = frames(anthropic);
                    a + &b
                } else if anthropic {
                    "{\"content\":[]}".into()
                } else {
                    "{\"choices\":[]}".into()
                };
                Mock::given(method("POST"))
                    .respond_with(
                        ResponseTemplate::new(200)
                            .set_body_string(body)
                            .set_delay(Duration::from_millis(180)),
                    )
                    .mount(&server)
                    .await;
                let d = driver(anthropic, server.uri(), if extend { 30 } else { 2000 });
                let mut req = request();
                req.metadata.timeout_override_ms = Some(if extend { 2000 } else { 30 });
                let ok = if streaming {
                    d.stream(req)
                        .collect::<Vec<_>>()
                        .await
                        .iter()
                        .all(Result::is_ok)
                } else {
                    d.complete(req).await.is_ok()
                };
                assert_eq!(
                    ok, extend,
                    "anthropic={anthropic} stream={streaming} extend={extend}"
                );
            }
        }
    }
}

#[tokio::test]
async fn malformed_tool_arguments_and_error_sources_are_safe() {
    use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};
    let server = MockServer::start().await;
    Mock::given(method("POST")).respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
        "choices":[{"message":{"content":null,"tool_calls":[{"id":"t","function":{"name":"f","arguments":"{broken"}}]}}]
    }))).mount(&server).await;
    assert!(matches!(
        driver(false, server.uri(), 1000).complete(request()).await,
        Err(LlmError::Provider {
            kind: LlmFailureKind::SchemaMismatch,
            ..
        })
    ));
    for anthropic in [false, true] {
        let server = MockServer::start().await;
        let body = if anthropic {
            r#"{"content":[{"type":"sk-secret"}]}"#
        } else {
            r#"{"choices":"sk-secret"}"#
        };
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .mount(&server)
            .await;
        let err = driver(anthropic, server.uri(), 1000)
            .complete(request())
            .await
            .unwrap_err();
        assert!(!format!("{err:?}").contains("sk-secret"));
    }
}

#[test]
fn configs_redact_keys_and_529_is_overload() {
    let cfg = OpenAiCompatibleDriverConfig {
        provider_id: "p".into(),
        base_url: "url".into(),
        model: "m".into(),
        api_key: Some("sk-secret".into()),
        timeout_ms: 1000,
        response_excerpt_chars: 100,
    };
    assert!(!format!("{cfg:?}").contains("sk-secret"));
    let cfg = AnthropicDriverConfig {
        provider_id: "p".into(),
        base_url: "url".into(),
        model: "m".into(),
        api_key: Some("sk-secret".into()),
        timeout_ms: 1000,
        response_excerpt_chars: 100,
        anthropic_version: "v".into(),
    };
    assert!(!format!("{cfg:?}").contains("sk-secret"));
    assert_eq!(
        error_classification::classify_provider_error(529, None, "overloaded"),
        LlmFailureKind::ProviderOverloaded
    );
}
