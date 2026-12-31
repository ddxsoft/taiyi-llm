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
    fn eof(&self, cx: &Context) -> LlmError;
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
                        let err = parser.eof(&cx);
                        return Some((Err(err), (None, parser, cx, decoder, pending, total)));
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
