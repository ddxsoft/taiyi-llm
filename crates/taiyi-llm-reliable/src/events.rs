use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::LlmRoute;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmFallbackEventKind {
    RouteFailed,
    FallbackSelected,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmFallbackEvent {
    pub kind: LlmFallbackEventKind,
    pub request_id: Option<String>,
    pub route_id: String,
    pub provider_id: String,
    pub model: String,
    pub failure_kind: Option<taiyi_llm_core::LlmFailureKind>,
    pub attempt: Option<usize>,
    pub credential_rotated: bool,
    pub status: Option<u16>,
    pub retry_after_ms: Option<u64>,
    pub diagnostic_code: Option<String>,
    pub stream_phase: Option<String>,
}

impl LlmFallbackEvent {
    pub fn new(
        kind: LlmFallbackEventKind,
        request_id: Option<String>,
        route: &LlmRoute,
        failure_kind: Option<taiyi_llm_core::LlmFailureKind>,
        attempt: Option<usize>,
        credential_rotated: bool,
    ) -> Self {
        Self {
            kind,
            request_id,
            route_id: route.route_id.clone(),
            provider_id: route.provider_id.clone(),
            model: route.model.clone(),
            failure_kind,
            attempt,
            credential_rotated,
            status: None,
            retry_after_ms: None,
            diagnostic_code: None,
            stream_phase: None,
        }
    }

    pub fn with_provider_metadata(
        mut self,
        status: Option<u16>,
        retry_after_ms: Option<u64>,
        body_excerpt: Option<&str>,
    ) -> Self {
        self.status = status;
        self.retry_after_ms = retry_after_ms;
        self.diagnostic_code = diagnostic_code_from_excerpt(body_excerpt);
        self
    }

    pub fn with_stream_phase(mut self, phase: impl Into<String>) -> Self {
        self.stream_phase = Some(phase.into());
        self
    }

    pub fn route_failed(
        request_id: impl Into<String>,
        route: LlmRoute,
        failure_kind: taiyi_llm_core::LlmFailureKind,
    ) -> Self {
        Self {
            kind: LlmFallbackEventKind::RouteFailed,
            request_id: Some(request_id.into()),
            route_id: route.route_id,
            provider_id: route.provider_id,
            model: route.model,
            failure_kind: Some(failure_kind),
            attempt: None,
            credential_rotated: false,
            status: None,
            retry_after_ms: None,
            diagnostic_code: None,
            stream_phase: None,
        }
    }
}

pub(crate) fn diagnostic_code_from_excerpt(excerpt: Option<&str>) -> Option<String> {
    let excerpt = excerpt?;
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(excerpt) {
        let structured = json
            .pointer("/error/code")
            .and_then(json_code_value)
            .or_else(|| json.pointer("/error/type").and_then(json_code_value))
            .or_else(|| json.get("code").and_then(json_code_value))
            .or_else(|| {
                json.get("type")
                    .and_then(json_code_value)
                    .filter(|value| !value.eq_ignore_ascii_case("error"))
            });
        if let Some(code) = structured {
            return Some(code.chars().take(64).collect());
        }
    }
    let candidate = excerpt
        .split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'))
        .find(|part| !part.is_empty())?;
    Some(candidate.chars().take(64).collect())
}

fn json_code_value(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty()
                && trimmed
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | ':'))
            {
                Some(trimmed.to_string())
            } else {
                None
            }
        }
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

#[async_trait::async_trait]
pub trait LlmFallbackEventSink: Send + Sync {
    async fn record(&self, event: LlmFallbackEvent) -> Result<(), taiyi_llm_core::LlmError>;
}

#[derive(Debug, Default)]
pub(crate) struct NoopFallbackEventSink;

#[async_trait::async_trait]
impl LlmFallbackEventSink for NoopFallbackEventSink {
    async fn record(&self, _event: LlmFallbackEvent) -> Result<(), taiyi_llm_core::LlmError> {
        Ok(())
    }
}

/// Keeps the complete event history in memory until the sink is dropped.
/// Intended for tests and finite diagnostics. Long-running hosts should inject
/// a sink with their own retention policy. The reliable builder does not use
/// this recorder by default.
#[derive(Debug, Default)]
pub struct RecordingFallbackEventSink {
    events: Mutex<Vec<LlmFallbackEvent>>,
}

impl RecordingFallbackEventSink {
    pub fn events(&self) -> Vec<LlmFallbackEvent> {
        self.events
            .lock()
            .expect("event sink mutex poisoned")
            .clone()
    }
}

#[async_trait::async_trait]
impl LlmFallbackEventSink for RecordingFallbackEventSink {
    async fn record(&self, event: LlmFallbackEvent) -> Result<(), taiyi_llm_core::LlmError> {
        self.events
            .lock()
            .expect("event sink mutex poisoned")
            .push(event);
        Ok(())
    }
}
