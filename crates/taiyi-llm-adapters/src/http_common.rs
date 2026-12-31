//! Shared HTTP execution helpers reused across provider adapters.

use std::time::Duration;

use futures_util::stream;
use taiyi_llm_core::{LlmContentBlock, LlmError, LlmFailureKind};

use crate::{
    error_classification::{bounded_body_excerpt, classify_provider_error},
    sse::{self, EventStream, Parser},
    transport::{self, HttpTransportPolicy},
};

pub(crate) struct HttpEndpoint<'a> {
    pub provider_id: &'a str,
    pub model: &'a str,
    pub response_excerpt_chars: usize,
    pub transport_policy: HttpTransportPolicy,
    pub timeout_ms: u64,
    pub stream_idle_timeout_ms: Option<u64>,
}

pub(crate) async fn send_complete(
    request: reqwest::RequestBuilder,
    endpoint: HttpEndpoint<'_>,
) -> Result<(u16, String), LlmError> {
    let response = request
        .timeout(Duration::from_millis(endpoint.timeout_ms))
        .send()
        .await
        .map_err(|err| LlmError::Provider {
            kind: LlmFailureKind::Transient,
            provider_id: Some(endpoint.provider_id.to_string()),
            model: Some(endpoint.model.to_string()),
            status: None,
            body_excerpt: None,
            retry_after_ms: None,
            source: Some(Box::new(err.without_url())),
        })?;

    let status = response.status();
    let retry_after = extract_retry_after(&response);
    let response_text = transport::read_text(
        response,
        endpoint.transport_policy,
        endpoint.provider_id,
        endpoint.model,
    )
    .await?;

    if !status.is_success() {
        return Err(provider_http_error(
            endpoint.provider_id,
            endpoint.model,
            status.as_u16(),
            retry_after.as_deref(),
            &response_text,
            endpoint.response_excerpt_chars,
        ));
    }

    Ok((status.as_u16(), response_text))
}

pub(crate) async fn open_sse_stream<P: Parser>(
    request: reqwest::RequestBuilder,
    endpoint: HttpEndpoint<'_>,
    parser: P,
) -> EventStream {
    let response = match endpoint.stream_idle_timeout_ms {
        // When an explicit per-chunk idle timeout is configured, bound only
        // header establishment with `timeout_ms` so healthy long streams are
        // not killed by reqwest's whole-body request timeout.
        Some(_) => {
            match tokio::time::timeout(Duration::from_millis(endpoint.timeout_ms), request.send())
                .await
            {
                Ok(Ok(response)) => response,
                Ok(Err(err)) => {
                    let error = LlmError::Provider {
                        kind: LlmFailureKind::Transient,
                        provider_id: Some(endpoint.provider_id.to_string()),
                        model: Some(endpoint.model.to_string()),
                        status: None,
                        body_excerpt: None,
                        retry_after_ms: None,
                        source: Some(Box::new(err.without_url())),
                    };
                    return Box::pin(stream::once(async move { Err(error) }));
                }
                Err(_) => {
                    let error = LlmError::provider(
                        LlmFailureKind::Transient,
                        Some(endpoint.provider_id.to_string()),
                        Some(endpoint.model.to_string()),
                        None,
                        Some(bounded_body_excerpt(
                            "SSE response header timed out",
                            endpoint.response_excerpt_chars,
                        )),
                        None,
                    );
                    return Box::pin(stream::once(async move { Err(error) }));
                }
            }
        }
        None => match request
            .timeout(Duration::from_millis(endpoint.timeout_ms))
            .send()
            .await
        {
            Ok(response) => response,
            Err(err) => {
                let error = LlmError::Provider {
                    kind: LlmFailureKind::Transient,
                    provider_id: Some(endpoint.provider_id.to_string()),
                    model: Some(endpoint.model.to_string()),
                    status: None,
                    body_excerpt: None,
                    retry_after_ms: None,
                    source: Some(Box::new(err.without_url())),
                };
                return Box::pin(stream::once(async move { Err(error) }));
            }
        },
    };

    let status = response.status();
    let retry_after = extract_retry_after(&response);
    if status.is_success() {
        let cx = sse::Context {
            provider: endpoint.provider_id.to_string(),
            model: endpoint.model.to_string(),
            excerpt: endpoint.response_excerpt_chars,
        };
        return sse::response_stream(
            response,
            parser,
            cx,
            endpoint.transport_policy.max_response_bytes,
            endpoint.stream_idle_timeout_ms.map(Duration::from_millis),
        );
    }

    let read_fut = transport::read_text(
        response,
        endpoint.transport_policy,
        endpoint.provider_id,
        endpoint.model,
    );
    let response_text = match endpoint.stream_idle_timeout_ms {
        Some(idle_ms) => {
            let error_body_timeout = Duration::from_millis(idle_ms.min(endpoint.timeout_ms).max(1));
            match tokio::time::timeout(error_body_timeout, read_fut).await {
                Ok(Ok(text)) => text,
                Ok(Err(err)) => return Box::pin(stream::once(async move { Err(err) })),
                Err(_) => {
                    let err = LlmError::provider(
                        LlmFailureKind::Transient,
                        Some(endpoint.provider_id.to_string()),
                        Some(endpoint.model.to_string()),
                        Some(status.as_u16()),
                        Some(bounded_body_excerpt(
                            "SSE error response body timed out",
                            endpoint.response_excerpt_chars,
                        )),
                        None,
                    );
                    return Box::pin(stream::once(async move { Err(err) }));
                }
            }
        }
        None => match read_fut.await {
            Ok(text) => text,
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        },
    };

    let err = provider_http_error(
        endpoint.provider_id,
        endpoint.model,
        status.as_u16(),
        retry_after.as_deref(),
        &response_text,
        endpoint.response_excerpt_chars,
    );
    Box::pin(stream::once(async move { Err(err) }))
}

pub(crate) fn extract_retry_after(response: &reqwest::Response) -> Option<String> {
    response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string)
}

pub(crate) fn provider_http_error(
    provider_id: &str,
    model: &str,
    status: u16,
    retry_after: Option<&str>,
    response_text: &str,
    excerpt_chars: usize,
) -> LlmError {
    let kind = classify_provider_error(status, retry_after, response_text);
    LlmError::provider(
        kind.clone(),
        Some(provider_id.to_string()),
        Some(model.to_string()),
        Some(status),
        Some(bounded_body_excerpt(response_text, excerpt_chars)),
        retry_after_ms(&kind),
    )
}

pub(crate) fn retry_after_ms(kind: &LlmFailureKind) -> Option<u64> {
    match kind {
        LlmFailureKind::RateLimited { retry_after_ms } => *retry_after_ms,
        _ => None,
    }
}

pub(crate) fn text_from_blocks(blocks: &[LlmContentBlock]) -> String {
    blocks
        .iter()
        .filter_map(|block| match block {
            LlmContentBlock::Text(text) | LlmContentBlock::Thinking(text) => Some(text.as_str()),
            LlmContentBlock::Image { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}
