use futures_util::StreamExt;
use serde_json::json;
use std::{
    io::{Read, Write},
    net::TcpListener,
    sync::mpsc,
    time::Duration,
};
use taiyi_llm_adapters::*;
use taiyi_llm_core::*;
use wiremock::{
    matchers::{method, path},
    Mock, MockServer, ResponseTemplate,
};

const LIMIT: usize = 1_048_576;
fn request() -> LlmRequest {
    LlmRequest {
        messages: vec![],
        system: None,
        tools: vec![],
        response_format: None,
        temperature: None,
        max_tokens: Some(512),
        metadata: Default::default(),
        ..Default::default()
    }
}
fn driver(anthropic: bool, url: &str) -> Box<dyn LlmDriver> {
    if anthropic {
        Box::new(AnthropicDriver::new(AnthropicDriverConfig {
            provider_id: "p".into(),
            base_url: url.into(),
            model: "m".into(),
            api_key: Some("TEST_ONLY".into()),
            anthropic_version: "2023-06-01".into(),
            timeout_ms: 3000,
            response_excerpt_chars: 64,
        }))
    } else {
        Box::new(OpenAiCompatibleDriver::new(OpenAiCompatibleDriverConfig {
            provider_id: "p".into(),
            base_url: url.into(),
            model: "m".into(),
            api_key: Some("TEST_ONLY".into()),
            timeout_ms: 3000,
            response_excerpt_chars: 64,
        }))
    }
}
fn route(anthropic: bool) -> &'static str {
    if anthropic {
        "/v1/messages"
    } else {
        "/chat/completions"
    }
}
fn success(anthropic: bool) -> String {
    if anthropic {
        json!({"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}).to_string()
    } else {
        json!({"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}).to_string()
    }
}
fn assert_limit(error: LlmError) {
    assert!(
        matches!(
            &error,
            LlmError::Provider(provider) if provider.kind == LlmFailureKind::NonRetryable
        ),
        "{error:?}"
    );
    let serialized = serde_json::to_string(&error).unwrap();
    assert!(!serialized.contains("PRIVATE_BODY"), "response body leaked");
}

// Hold the socket open after sending bytes: the reader must stop at the limit,
// rather than wait for EOF, request timeout, JSON parsing or excerpt truncation.
fn held_response(
    status: u16,
    body: &[u8],
    chunked: bool,
    declared: Option<usize>,
) -> (String, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    let body = body.to_vec();
    std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut received = vec![];
        let mut buf = [0; 4096];
        loop {
            let n = socket.read(&mut buf).unwrap();
            if n == 0 {
                return;
            }
            received.extend_from_slice(&buf[..n]);
            if let Some(end) = received.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&received[..end]);
                let length = head
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                if received.len() >= end + 4 + length {
                    break;
                }
            }
        }
        let mut header = format!(
            "HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nConnection: close\r\n"
        );
        if chunked {
            header.push_str("Transfer-Encoding: chunked\r\n");
        }
        if let Some(n) = declared {
            header.push_str(&format!("Content-Length: {n}\r\n"));
        }
        header.push_str("\r\n");
        let _ = socket.write_all(header.as_bytes());
        if chunked {
            let _ = write!(socket, "{:x}\r\n", body.len());
        }
        let _ = socket.write_all(&body);
        if chunked {
            let _ = socket.write_all(b"\r\n");
        }
        let _ = socket.flush();
        let _ = rx.recv_timeout(Duration::from_secs(3));
        if chunked {
            let _ = socket.write_all(b"0\r\n\r\n");
        }
    });
    (url, tx)
}

#[tokio::test]
async fn complete_accepts_exact_limit_and_rejects_one_byte_over_for_both_protocols() {
    for anthropic in [false, true] {
        for extra in [0, 1] {
            let server = MockServer::start().await;
            let mut body = success(anthropic);
            body.push_str(&" ".repeat(LIMIT + extra - body.len()));
            Mock::given(method("POST"))
                .and(path(route(anthropic)))
                .respond_with(ResponseTemplate::new(200).set_body_string(body))
                .mount(&server)
                .await;
            let result = driver(anthropic, &server.uri()).complete(request()).await;
            if extra == 0 {
                result.unwrap();
            } else {
                assert_limit(result.unwrap_err());
            }
            assert_eq!(server.received_requests().await.unwrap().len(), 1);
        }
    }
}

#[tokio::test]
async fn content_length_over_limit_rejects_without_waiting_for_body() {
    for anthropic in [false, true] {
        let (url, _hold) = held_response(200, b"", false, Some(LIMIT + 1));
        let result = tokio::time::timeout(
            Duration::from_millis(700),
            driver(anthropic, &url).complete(request()),
        )
        .await
        .expect("read oversized declared body instead of rejecting headers");
        assert_limit(result.unwrap_err());
    }
}

#[tokio::test]
async fn chunked_and_unknown_length_bodies_stop_before_eof_on_success_and_error() {
    for anthropic in [false, true] {
        for status in [200, 500] {
            for chunked in [false, true] {
                let body = format!("PRIVATE_BODY{}", "x".repeat(LIMIT));
                let (url, _hold) = held_response(status, body.as_bytes(), chunked, None);
                let result = tokio::time::timeout(
                    Duration::from_millis(700),
                    driver(anthropic, &url).complete(request()),
                )
                .await
                .expect("body was buffered until EOF instead of enforcing byte limit");
                assert_limit(result.unwrap_err());
            }
        }
    }
}

#[tokio::test]
async fn streaming_error_body_is_bounded_before_eof() {
    for anthropic in [false, true] {
        let (url, _hold) = held_response(500, "x".repeat(LIMIT + 1).as_bytes(), true, None);
        let mut stream = driver(anthropic, &url).stream(request());
        let error = tokio::time::timeout(Duration::from_millis(700), stream.next())
            .await
            .expect("stream error buffered until EOF")
            .unwrap()
            .unwrap_err();
        assert_limit(error);
        assert!(stream.next().await.is_none());
    }
}

#[tokio::test]
async fn streaming_unterminated_record_is_bounded_before_eof() {
    for anthropic in [false, true] {
        let (url, _hold) = held_response(
            200,
            format!("data: {}", "x".repeat(LIMIT)).as_bytes(),
            true,
            None,
        );
        let mut stream = driver(anthropic, &url).stream(request());
        let error = tokio::time::timeout(Duration::from_millis(700), stream.next())
            .await
            .expect("unterminated SSE record grew until EOF")
            .unwrap()
            .unwrap_err();
        assert_limit(error);
        assert!(stream.next().await.is_none());
    }
}

#[tokio::test]
async fn redirects_never_send_a_second_request_in_complete_or_stream() {
    for anthropic in [false, true] {
        for streaming in [false, true] {
            for status in [301, 302, 303, 307, 308] {
                let server = MockServer::start().await;
                Mock::given(path(route(anthropic)))
                    .respond_with(
                        ResponseTemplate::new(status)
                            .insert_header("Location", format!("{}/target", server.uri()).as_str()),
                    )
                    .mount(&server)
                    .await;
                Mock::given(path("/target"))
                    .respond_with(ResponseTemplate::new(200).set_body_string(success(anthropic)))
                    .mount(&server)
                    .await;
                let d = driver(anthropic, &server.uri());
                if streaming {
                    let _ = d.stream(request()).collect::<Vec<_>>().await;
                } else {
                    let _ = d.complete(request()).await;
                }
                assert_eq!(
                    server.received_requests().await.unwrap().len(),
                    1,
                    "redirect={status}, stream={streaming}, anthropic={anthropic}"
                );
            }
        }
    }
}
