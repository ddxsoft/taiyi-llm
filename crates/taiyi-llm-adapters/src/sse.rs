//! Pull-based SSE framing. Only the current record and unread network chunk are buffered.
use futures_core::Stream;
use futures_util::stream;
use std::{collections::VecDeque, pin::Pin, time::Duration};
use taiyi_llm_core::{LlmError, LlmFailureKind, LlmStreamEvent};

pub(crate) type EventStream = Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>>;

#[derive(Clone)]
pub(crate) struct Context {
    pub provider: String,
    pub model: String,
    pub excerpt: usize,
}
impl Context {
    pub fn error(&self, kind: LlmFailureKind, text: &str) -> LlmError {
        LlmError::provider(
            kind,
            Some(self.provider.clone()),
            Some(self.model.clone()),
            None,
            Some(crate::error_classification::bounded_body_excerpt(
                text,
                self.excerpt,
            )),
            None,
        )
    }
    pub fn schema(&self, text: &str, err: serde_json::Error) -> LlmError {
        LlmError::provider_with_source(
            LlmFailureKind::SchemaMismatch,
            Some(self.provider.clone()),
            Some(self.model.clone()),
            None,
            Some(crate::error_classification::bounded_body_excerpt(
                text,
                self.excerpt,
            )),
            None,
            safe_json_error(err),
        )
    }
}

// serde's data errors can embed the rejected provider value. Keep only location/category.
pub(crate) fn safe_json_error(err: serde_json::Error) -> Box<dyn std::error::Error + Send + Sync> {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!(
            "JSON {:?} error at line {} column {}",
            err.classify(),
            err.line(),
            err.column()
        ),
    ))
}

const MAX_STOP_SEQUENCES: usize = 16;
const MAX_STOP_SEQUENCE_CHARS: usize = 256;
const MAX_JSON_SCHEMA_NAME_BYTES: usize = 64;

pub(crate) fn validate_request(req: &taiyi_llm_core::LlmRequest) -> Result<(), LlmError> {
    if req.metadata.cancellation.is_some() {
        return Err(LlmError::Cancelled {
            message: "request cancelled".into(),
        });
    }
    if let Some(temperature) = req.temperature {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(LlmError::unsupported(
                "temperature must be a finite non-negative number",
            ));
        }
    }
    if let Some(top_p) = req.top_p {
        if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
            return Err(LlmError::unsupported(
                "top_p must be a finite number in 0.0..=1.0",
            ));
        }
    }
    if let Some(stop_sequences) = &req.stop_sequences {
        if stop_sequences.len() > MAX_STOP_SEQUENCES {
            return Err(LlmError::unsupported(
                "stop_sequences cannot contain more than 16 entries",
            ));
        }
        for stop in stop_sequences {
            if stop.is_empty() || stop.chars().count() > MAX_STOP_SEQUENCE_CHARS {
                return Err(LlmError::unsupported(
                    "stop sequence must be non-empty and at most 256 characters",
                ));
            }
        }
    }
    if let Some(tool_choice) = &req.tool_choice {
        match tool_choice {
            taiyi_llm_core::LlmToolChoice::Auto | taiyi_llm_core::LlmToolChoice::None => {}
            taiyi_llm_core::LlmToolChoice::Required => {
                if req.tools.is_empty() {
                    return Err(LlmError::unsupported(
                        "tool_choice=required requires at least one declared tool",
                    ));
                }
            }
            taiyi_llm_core::LlmToolChoice::Tool { name } => {
                if name.trim().is_empty() || !req.tools.iter().any(|tool| tool.name == *name) {
                    return Err(LlmError::unsupported(
                        "tool_choice references an undeclared tool",
                    ));
                }
            }
        }
    }
    if let Some(taiyi_llm_core::LlmResponseFormat::JsonSchema { name, schema, .. }) =
        &req.response_format
    {
        if name.is_empty()
            || name.len() > MAX_JSON_SCHEMA_NAME_BYTES
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(LlmError::unsupported(
                "json_schema name must be 1..=64 ASCII alphanumeric, '_' or '-' characters",
            ));
        }
        if !schema.is_object() {
            return Err(LlmError::unsupported(
                "json_schema schema must be a JSON object",
            ));
        }
    }
    Ok(())
}

pub(crate) trait Parser: Send + 'static {
    fn record(&mut self, data: &str, cx: &Context) -> Vec<Result<LlmStreamEvent, LlmError>>;
    fn done(&self) -> bool;
    /// Invoked once when the HTTP response reaches clean EOF before `done()` returned true.
    fn on_eof(&mut self, cx: &Context) -> Vec<Result<LlmStreamEvent, LlmError>>;
}

#[derive(Default)]
struct Decoder {
    bytes: VecDeque<u8>,
    line: Vec<u8>,
    data: Vec<String>,
    skip_lf: bool,
}
impl Decoder {
    fn record(&mut self) -> Result<Option<String>, std::str::Utf8Error> {
        while let Some(b) = self.bytes.pop_front() {
            if self.skip_lf {
                self.skip_lf = false;
                if b == b'\n' {
                    continue;
                }
            }
            if b != b'\r' && b != b'\n' {
                self.line.push(b);
                continue;
            }
            self.skip_lf = b == b'\r';
            let bytes = std::mem::take(&mut self.line);
            let line = std::str::from_utf8(&bytes)?;
            if line.is_empty() {
                if !self.data.is_empty() {
                    return Ok(Some(std::mem::take(&mut self.data).join("\n")));
                }
            } else if let Some(value) = line.strip_prefix("data:") {
                self.data
                    .push(value.strip_prefix(' ').unwrap_or(value).to_string());
            }
        }
        Ok(None)
    }

    fn flush(&mut self) -> Result<Option<String>, std::str::Utf8Error> {
        if !self.line.is_empty() {
            let bytes = std::mem::take(&mut self.line);
            let line = std::str::from_utf8(&bytes)?;
            if let Some(value) = line.strip_prefix("data:") {
                self.data
                    .push(value.strip_prefix(' ').unwrap_or(value).to_string());
            }
        }
        if !self.data.is_empty() {
            return Ok(Some(std::mem::take(&mut self.data).join("\n")));
        }
        Ok(None)
    }
}

pub(crate) fn response_stream<P: Parser>(
    response: reqwest::Response,
    parser: P,
    cx: Context,
    max_response_bytes: usize,
    stream_idle_timeout: Option<Duration>,
) -> EventStream {
    let status = response.status().as_u16();
    if response
        .content_length()
        .is_some_and(|n| n > max_response_bytes as u64)
    {
        let err = crate::transport::limit_error(&cx.provider, &cx.model, Some(status));
        return Box::pin(stream::once(async move { Err(err) }));
    }
    let state = (
        Some(response),
        parser,
        cx,
        Decoder::default(),
        VecDeque::new(),
        0usize,
    );
    Box::pin(stream::unfold(
        state,
        move |(mut response, mut parser, cx, mut decoder, mut pending, mut total)| async move {
            loop {
                if let Some(event) = pending.pop_front() {
                    return Some((event, (response, parser, cx, decoder, pending, total)));
                }
                if parser.done() {
                    return None;
                }
                let current = response.as_mut()?;
                match decoder.record() {
                    Ok(Some(data)) => {
                        pending.extend(parser.record(&data, &cx));
                        if pending.iter().any(Result::is_err) || parser.done() {
                            response = None;
                        }
                        continue;
                    }
                    Err(_) => {
                        let err = cx.error(
                            LlmFailureKind::SchemaMismatch,
                            "invalid UTF-8 in SSE record",
                        );
                        return Some((Err(err), (None, parser, cx, decoder, pending, total)));
                    }
                    Ok(None) => {}
                }
                let chunk_result = match stream_idle_timeout {
                    Some(idle) => match tokio::time::timeout(idle, current.chunk()).await {
                        Ok(res) => res,
                        Err(_) => {
                            let err =
                                cx.error(LlmFailureKind::Transient, "SSE stream idle timeout");
                            return Some((Err(err), (None, parser, cx, decoder, pending, total)));
                        }
                    },
                    None => current.chunk().await,
                };
                match chunk_result {
                    Ok(Some(bytes)) => {
                        if bytes.len() > max_response_bytes.saturating_sub(total) {
                            let err = crate::transport::limit_error(
                                &cx.provider,
                                &cx.model,
                                Some(status),
                            );
                            return Some((
                                Err(err),
                                (None, parser, cx, Decoder::default(), VecDeque::new(), total),
                            ));
                        }
                        total += bytes.len();
                        decoder.bytes.extend(bytes);
                    }
                    Ok(None) => {
                        response = None;
                        match decoder.flush() {
                            Ok(Some(data)) => {
                                pending.extend(parser.record(&data, &cx));
                            }
                            Ok(None) => {}
                            Err(_) => {
                                let err = cx.error(
                                    LlmFailureKind::SchemaMismatch,
                                    "invalid UTF-8 in SSE record",
                                );
                                pending.push_back(Err(err));
                            }
                        }
                        if !pending.iter().any(Result::is_err) && !parser.done() {
                            pending.extend(parser.on_eof(&cx));
                        }
                        if let Some(event) = pending.pop_front() {
                            return Some((event, (response, parser, cx, decoder, pending, total)));
                        }
                        return None;
                    }
                    Err(_) => {
                        let err = cx.error(
                            LlmFailureKind::Transient,
                            "SSE transport failed or timed out",
                        );
                        return Some((Err(err), (None, parser, cx, decoder, pending, total)));
                    }
                }
            }
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use taiyi_llm_core::LlmFinishReason;
    use wiremock::{
        matchers::{method, path},
        Mock, MockServer, ResponseTemplate,
    };

    #[derive(Default)]
    struct EofClosingParser {
        chunks: Vec<String>,
        allow_clean_eof: bool,
    }

    impl Parser for EofClosingParser {
        fn record(&mut self, data: &str, _cx: &Context) -> Vec<Result<LlmStreamEvent, LlmError>> {
            let mut events = Vec::new();
            if self.chunks.is_empty() {
                events.push(Ok(LlmStreamEvent::MessageStart));
            }
            self.chunks.push(data.to_string());
            events.push(Ok(LlmStreamEvent::TextDelta(data.to_string())));
            events
        }

        fn done(&self) -> bool {
            false
        }

        fn on_eof(&mut self, cx: &Context) -> Vec<Result<LlmStreamEvent, LlmError>> {
            if self.allow_clean_eof && !self.chunks.is_empty() {
                vec![Ok(LlmStreamEvent::MessageEnd {
                    finish_reason: Some(LlmFinishReason::Stop),
                })]
            } else {
                vec![Err(
                    cx.error(LlmFailureKind::Transient, "truncated stream on EOF")
                )]
            }
        }
    }

    #[test]
    fn decoder_flush_emits_trailing_data_without_blank_line_or_newline() {
        let mut decoder = Decoder::default();
        decoder.bytes.extend(b"data: final-payload");
        assert_eq!(decoder.record().unwrap(), None);
        assert_eq!(decoder.flush().unwrap(), Some("final-payload".to_string()));
        assert_eq!(decoder.flush().unwrap(), None);
    }

    #[tokio::test]
    async fn response_stream_flushes_final_record_and_invokes_on_eof_cleanly() {
        let server = MockServer::start().await;
        // No trailing blank line after the second SSE record (simulates Gemini-style EOF).
        let body = "data: part1\n\ndata: part2";
        Mock::given(method("GET"))
            .and(path("/sse"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
            .mount(&server)
            .await;

        let resp = reqwest::Client::new()
            .get(format!("{}/sse", server.uri()))
            .send()
            .await
            .unwrap();
        let cx = Context {
            provider: "test".into(),
            model: "m".into(),
            excerpt: 128,
        };
        let events: Vec<_> = response_stream(
            resp,
            EofClosingParser {
                chunks: Vec::new(),
                allow_clean_eof: true,
            },
            cx,
            1024 * 1024,
            None,
        )
        .collect()
        .await;

        assert_eq!(events.len(), 4);
        assert_eq!(events[0].as_ref().unwrap(), &LlmStreamEvent::MessageStart);
        assert_eq!(
            events[1].as_ref().unwrap(),
            &LlmStreamEvent::TextDelta("part1".into())
        );
        assert_eq!(
            events[2].as_ref().unwrap(),
            &LlmStreamEvent::TextDelta("part2".into())
        );
        assert_eq!(
            events[3].as_ref().unwrap(),
            &LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            }
        );
    }

    #[tokio::test]
    async fn response_stream_emits_error_when_on_eof_rejects_truncation() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/sse-trunc"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw("data: partial\n\n", "text/event-stream"),
            )
            .mount(&server)
            .await;

        let resp = reqwest::Client::new()
            .get(format!("{}/sse-trunc", server.uri()))
            .send()
            .await
            .unwrap();
        let cx = Context {
            provider: "test".into(),
            model: "m".into(),
            excerpt: 128,
        };
        let events: Vec<_> = response_stream(
            resp,
            EofClosingParser {
                chunks: Vec::new(),
                allow_clean_eof: false,
            },
            cx,
            1024 * 1024,
            None,
        )
        .collect()
        .await;

        assert_eq!(events.len(), 3);
        assert!(events[0].is_ok());
        assert!(events[1].is_ok());
        let err = events[2].as_ref().unwrap_err();
        assert_eq!(err.failure_kind(), Some(&LlmFailureKind::Transient));
    }

    #[test]
    fn decoder_flush_handles_crlf_multiline_data_without_trailing_blank_line() {
        let mut decoder = Decoder::default();
        decoder.bytes.extend(b"data: line1\r\ndata: line2");
        assert_eq!(decoder.record().unwrap(), None);
        assert_eq!(decoder.flush().unwrap(), Some("line1\nline2".to_string()));
    }

    #[tokio::test]
    async fn response_stream_invalid_utf8_at_eof_returns_schema_mismatch_without_on_eof() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/sse-bad-utf8"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(b"data: \xff\xfe".to_vec(), "text/event-stream"),
            )
            .mount(&server)
            .await;

        let resp = reqwest::Client::new()
            .get(format!("{}/sse-bad-utf8", server.uri()))
            .send()
            .await
            .unwrap();
        let cx = Context {
            provider: "test".into(),
            model: "m".into(),
            excerpt: 128,
        };
        let events: Vec<_> = response_stream(
            resp,
            EofClosingParser {
                chunks: Vec::new(),
                allow_clean_eof: true,
            },
            cx,
            1024 * 1024,
            None,
        )
        .collect()
        .await;

        assert_eq!(events.len(), 1);
        let err = events[0].as_ref().unwrap_err();
        assert_eq!(err.failure_kind(), Some(&LlmFailureKind::SchemaMismatch));
    }

    #[tokio::test]
    async fn response_stream_empty_eof_invokes_on_eof_error() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/sse-empty"))
            .respond_with(ResponseTemplate::new(200).set_body_raw("", "text/event-stream"))
            .mount(&server)
            .await;

        let resp = reqwest::Client::new()
            .get(format!("{}/sse-empty", server.uri()))
            .send()
            .await
            .unwrap();
        let cx = Context {
            provider: "test".into(),
            model: "m".into(),
            excerpt: 128,
        };
        let events: Vec<_> = response_stream(
            resp,
            EofClosingParser {
                chunks: Vec::new(),
                allow_clean_eof: true,
            },
            cx,
            1024 * 1024,
            None,
        )
        .collect()
        .await;

        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0].as_ref().unwrap_err().failure_kind(),
            Some(&LlmFailureKind::Transient)
        );
    }

    #[derive(Default)]
    struct SentinelDoneParser {
        done: bool,
        on_eof_called: bool,
    }

    impl Parser for SentinelDoneParser {
        fn record(&mut self, data: &str, _cx: &Context) -> Vec<Result<LlmStreamEvent, LlmError>> {
            if data == "[DONE]" {
                self.done = true;
                return vec![Ok(LlmStreamEvent::MessageEnd {
                    finish_reason: Some(LlmFinishReason::Stop),
                })];
            }
            vec![Ok(LlmStreamEvent::TextDelta(data.to_string()))]
        }

        fn done(&self) -> bool {
            self.done
        }

        fn on_eof(&mut self, cx: &Context) -> Vec<Result<LlmStreamEvent, LlmError>> {
            self.on_eof_called = true;
            vec![Err(cx.error(
                LlmFailureKind::Transient,
                "on_eof should not be called after done",
            ))]
        }
    }

    #[tokio::test]
    async fn response_stream_flush_completing_parser_skips_on_eof() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/sse-done-no-blank"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("data: hi\n\ndata: [DONE]", "text/event-stream"),
            )
            .mount(&server)
            .await;

        let resp = reqwest::Client::new()
            .get(format!("{}/sse-done-no-blank", server.uri()))
            .send()
            .await
            .unwrap();
        let cx = Context {
            provider: "test".into(),
            model: "m".into(),
            excerpt: 128,
        };
        let events: Vec<_> =
            response_stream(resp, SentinelDoneParser::default(), cx, 1024 * 1024, None)
                .collect()
                .await;

        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0].as_ref().unwrap(),
            &LlmStreamEvent::TextDelta("hi".into())
        );
        assert_eq!(
            events[1].as_ref().unwrap(),
            &LlmStreamEvent::MessageEnd {
                finish_reason: Some(LlmFinishReason::Stop),
            }
        );
    }
}
