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
        }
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
        }
    }
}

#[async_trait::async_trait]
pub trait LlmFallbackEventSink: Send + Sync {
    async fn record(&self, event: LlmFallbackEvent) -> Result<(), taiyi_llm_core::LlmError>;
}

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
