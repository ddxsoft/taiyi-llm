//! Shared HTTP boundaries. Limits apply to bytes actually read, including errors.
use std::{fmt, time::Duration};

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

/// Connection-pool and connect-timeout configuration for [`SharedHttpClient`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpClientConfig {
    /// TCP + TLS handshake timeout. `None` disables the connect timeout.
    pub connect_timeout_ms: Option<u64>,
    /// Idle keep-alive connection lifetime in the pool.
    pub pool_idle_timeout_ms: Option<u64>,
    /// Maximum idle connections retained per host.
    pub pool_max_idle_per_host: Option<usize>,
}

impl Default for HttpClientConfig {
    fn default() -> Self {
        Self {
            connect_timeout_ms: Some(10_000),
            pool_idle_timeout_ms: Some(90_000),
            pool_max_idle_per_host: None,
        }
    }
}

/// Reusable HTTP client with redirects and transport-level retries disabled.
///
/// Cloning is cheap (`Arc`-backed) and shares the underlying connection pool
/// across routes and credential rotations when passed via `with_http_client`.
#[derive(Clone)]
pub struct SharedHttpClient {
    client: reqwest::Client,
}

impl fmt::Debug for SharedHttpClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedHttpClient").finish_non_exhaustive()
    }
}

impl SharedHttpClient {
    pub fn new(config: HttpClientConfig) -> Result<Self, LlmError> {
        if config.connect_timeout_ms == Some(0) {
            return Err(LlmError::unsupported(
                "connect_timeout_ms must be greater than zero",
            ));
        }
        if config.pool_idle_timeout_ms == Some(0) {
            return Err(LlmError::unsupported(
                "pool_idle_timeout_ms must be greater than zero",
            ));
        }

        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never());

        if let Some(ms) = config.connect_timeout_ms {
            builder = builder.connect_timeout(Duration::from_millis(ms));
        }
        if let Some(ms) = config.pool_idle_timeout_ms {
            builder = builder.pool_idle_timeout(Duration::from_millis(ms));
        }
        if let Some(max_idle) = config.pool_max_idle_per_host {
            builder = builder.pool_max_idle_per_host(max_idle);
        }

        let client = builder
            .build()
            .map_err(|err| LlmError::unsupported(format!("invalid HTTP client config: {err}")))?;

        Ok(Self { client })
    }

    pub fn default_client() -> Self {
        Self::new(HttpClientConfig::default()).expect("default HTTP client config should be valid")
    }

    pub(crate) fn client(&self) -> &reqwest::Client {
        &self.client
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
