use taiyi_llm_core::{LlmError, LlmRequest};
use taiyi_llm_config::{validate_runtime_config, LlmRuntimeConfig};
use taiyi_llm_reliable::LlmFallbackEvent;

#[test]
fn agentos_decision_fixture_deserializes_to_llm_request() {
    let fixture = include_str!("../../../examples/agentos_json_decision_request.json");
    let request: LlmRequest = serde_json::from_str(fixture).unwrap();

    assert_eq!(
        request.metadata.request_id.as_deref(),
        Some("agentos-decision-req-1")
    );
    assert_eq!(
        request.response_format,
        Some(taiyi_llm_core::LlmResponseFormat::JsonObject)
    );
}

#[test]
fn zen_agent_tool_call_fixture_deserializes_to_llm_request() {
    let fixture = include_str!("../../../examples/zen_agent_tool_call_request.json");
    let request: LlmRequest = serde_json::from_str(fixture).unwrap();

    assert_eq!(
        request.metadata.request_id.as_deref(),
        Some("zen-agent-tool-req-1")
    );
    assert_eq!(request.tools.len(), 1);
}

#[test]
fn provider_error_fixture_deserializes_to_llm_error() {
    let fixture = include_str!("../../../examples/provider_error_fixture.json");
    let error: LlmError = serde_json::from_str(fixture).unwrap();

    assert!(format!("{error:?}").contains("RateLimited"));
}

#[test]
fn fallback_event_fixture_deserializes_without_secrets() {
    let fixture = include_str!("../../../examples/fallback_event_fixture.json");
    let event: LlmFallbackEvent = serde_json::from_str(fixture).unwrap();

    assert_eq!(
        event.request_id.as_deref(),
        Some("agentos-decision-req-1")
    );
    assert!(!format!("{event:?}").contains("sk-"));
}

#[test]
fn runtime_config_fixture_deserializes_and_validates() {
    let fixture = include_str!("../../../examples/runtime_config_fixture.json");
    let config: LlmRuntimeConfig = serde_json::from_str(fixture).unwrap();

    validate_runtime_config(&config).unwrap();
    assert_eq!(config.profiles[0].routes.len(), 3);
}
