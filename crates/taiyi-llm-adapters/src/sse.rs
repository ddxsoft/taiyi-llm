//! Pull-based SSE framing. Only the current record and unread network chunk are buffered.
use futures_core::Stream;
use futures_util::stream;
use std::{collections::VecDeque, pin::Pin};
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
        LlmError::Provider {
            kind: LlmFailureKind::SchemaMismatch,
            provider_id: Some(self.provider.clone()),
            model: Some(self.model.clone()),
            status: None,
            body_excerpt: Some(crate::error_classification::bounded_body_excerpt(
                text,
                self.excerpt,
            )),
            retry_after_ms: None,
            source: Some(safe_json_error(err)),
        }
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

pub(crate) fn validate_request(req: &taiyi_llm_core::LlmRequest) -> Result<(), LlmError> {
    use taiyi_llm_core::{LlmContentBlock, LlmMessage};
    if req.metadata.cancellation.is_some() {
        return Err(LlmError::Cancelled {
            message: "request cancelled".into(),
        });
    }
    let image = |blocks: &[LlmContentBlock]| {
        blocks
            .iter()
            .any(|b| matches!(b, LlmContentBlock::Image { .. }))
    };
    if req.system.as_deref().is_some_and(image)
        || req.messages.iter().any(|m| match m {
            LlmMessage::User { content } | LlmMessage::Tool { content, .. } => image(content),
            LlmMessage::Assistant { content, .. } => content.as_deref().is_some_and(image),
        })
    {
        return Err(LlmError::Unsupported {
            message: "image input is not supported by this adapter".into(),
        });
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
                match current.chunk().await {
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
