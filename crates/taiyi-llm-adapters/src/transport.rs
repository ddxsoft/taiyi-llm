//! Shared HTTP boundaries. Limits apply to bytes actually read, including errors.
use taiyi_llm_core::{LlmError, LlmFailureKind};

/// HTTP adapters never follow redirects or perform transport-level retries.
/// The byte budget includes the entire response, or the cumulative SSE stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpTransportPolicy {
    /// Zero rejects every nonempty response. This is independent of excerpt size.
    pub max_response_bytes: usize,
}

impl Default for HttpTransportPolicy {
    fn default() -> Self {
        Self {
            max_response_bytes: 1_048_576,
        }
    }
}

pub(crate) fn limit_error(provider: &str, model: &str, status: Option<u16>) -> LlmError {
    LlmError::Provider {
        kind: LlmFailureKind::NonRetryable,
        provider_id: Some(provider.into()),
        model: Some(model.into()),
        status,
        body_excerpt: None,
        retry_after_ms: None,
        source: Some(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "response body exceeded configured byte limit",
        ))),
    }
}

pub(crate) async fn read_text(
    mut response: reqwest::Response,
    policy: HttpTransportPolicy,
    provider: &str,
    model: &str,
) -> Result<String, LlmError> {
    let status = response.status().as_u16();
    if response
        .content_length()
        .is_some_and(|n| n > policy.max_response_bytes as u64)
    {
        return Err(limit_error(provider, model, Some(status)));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|err| LlmError::Provider {
        kind: LlmFailureKind::Transient,
        provider_id: Some(provider.into()),
        model: Some(model.into()),
        status: Some(status),
        body_excerpt: None,
        retry_after_ms: None,
        source: Some(Box::new(err.without_url())),
    })? {
        if chunk.len() > policy.max_response_bytes.saturating_sub(bytes.len()) {
            return Err(limit_error(provider, model, Some(status)));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}
