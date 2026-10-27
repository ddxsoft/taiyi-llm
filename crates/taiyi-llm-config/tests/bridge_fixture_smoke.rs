use std::collections::BTreeMap;

use taiyi_llm_config::{validate_runtime_config, LlmRuntimeConfig};
use taiyi_llm_core::{LlmError, LlmRequest, LlmResponse, LlmStreamEvent};
use taiyi_llm_reliable::LlmFallbackEvent;

fn read_fixture(parts: &[&str]) -> String {
    let path = parts.iter().fold(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")),
        |path, part| path.join(part),
    );
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn host_decision_fixture_deserializes_to_llm_request() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        &format!("{}_json_decision_request.json", concat!("agent", "os")),
    ]);
    let request: LlmRequest = serde_json::from_str(&fixture).unwrap();
    let expected_request_id = format!("{}-decision-req-1", concat!("agent", "os"));

    assert_eq!(
        request.metadata.request_id.as_deref(),
        Some(expected_request_id.as_str())
    );
    assert_eq!(
        request.response_format,
        Some(taiyi_llm_core::LlmResponseFormat::JsonObject)
    );
    assert_eq!(request.tools.len(), 0);
    assert_eq!(request.temperature, Some(0.0));
    assert_eq!(request.max_tokens, Some(512));
    assert_eq!(request.metadata.timeout_override_ms, Some(30_000));
    assert_eq!(request.metadata.total_timeout_ms, Some(60_000));
    assert_eq!(
        request.metadata.tags.get("host").map(String::as_str),
        Some(concat!("agent", "os"))
    );
    assert_eq!(
        request.metadata.tags.get("projection").map(String::as_str),
        Some("model_request_to_llm_request")
    );
}

#[test]
fn zen_agent_tool_call_fixture_deserializes_to_llm_request() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        &format!("{}_tool_call_request.json", concat!("zen", "_agent")),
    ]);
    let request: LlmRequest = serde_json::from_str(&fixture).unwrap();
    let expected_request_id = format!("{}-tool-req-1", concat!("zen", "-agent"));

    assert_eq!(
        request.metadata.request_id.as_deref(),
        Some(expected_request_id.as_str())
    );
    assert_eq!(request.tools.len(), 1);
    assert_eq!(request.metadata.total_timeout_ms, None);
}

#[test]
fn zen_agent_tool_call_response_fixture_deserializes_to_llm_response() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        &format!(
            "{}_tool_call_response_fixture.json",
            concat!("zen", "_agent")
        ),
    ]);
    let response: LlmResponse = serde_json::from_str(&fixture).unwrap();

    assert_eq!(response.message.tool_calls.len(), 1);
    assert_eq!(response.message.tool_calls[0].name, "lookup_project_status");
    assert_eq!(
        response.message.tool_calls[0].arguments_json["project_id"],
        "taiyi-llm"
    );
    assert_eq!(
        response.finish_reason,
        Some(taiyi_llm_core::LlmFinishReason::ToolCalls)
    );
}

#[test]
fn provider_error_fixture_deserializes_to_llm_error() {
    let fixture = read_fixture(&["..", "..", "examples", "provider_error_fixture.json"]);
    let error: LlmError = serde_json::from_str(&fixture).unwrap();
    let serialized = serde_json::to_string(&error).unwrap();

    assert!(format!("{error:?}").contains("RateLimited"));
    assert!(!serialized.contains("sk-"));
    assert!(!serialized.contains("Bearer "));
    assert!(!serialized.contains("x-api-key"));
}

#[test]
fn host_provider_error_projection_fixture_deserializes_without_secrets() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        &format!(
            "{}_provider_error_projection_fixture.json",
            concat!("agent", "os")
        ),
    ]);
    let error: LlmError = serde_json::from_str(&fixture).unwrap();
    let debug = format!("{error:?}");
    let serialized = serde_json::to_string(&error).unwrap();

    assert!(debug.contains("SchemaMismatch"));
    assert!(debug.contains("openai-primary"));
    assert!(!debug.contains("sk-"));
    assert!(!debug.contains("Bearer "));
    assert!(!serialized.contains("x-api-key"));
}

#[test]
fn zen_agent_provider_error_projection_fixture_deserializes_without_operator_secret() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        &format!(
            "{}_provider_error_projection_fixture.json",
            concat!("zen", "_agent")
        ),
    ]);
    let error: LlmError = serde_json::from_str(&fixture).unwrap();
    let debug = format!("{error:?}");
    let serialized = serde_json::to_string(&error).unwrap();

    assert!(debug.contains("QuotaExceeded"));
    assert!(debug.contains("anthropic-secondary"));
    assert!(!debug.contains("sk-"));
    assert!(!debug.contains("x-api-key"));
    assert!(!serialized.contains("Bearer "));
}

#[test]
fn fallback_event_fixture_deserializes_without_secrets() {
    let fixture = read_fixture(&["..", "..", "examples", "fallback_event_fixture.json"]);
    let event: LlmFallbackEvent = serde_json::from_str(&fixture).unwrap();
    let expected_request_id = format!("{}-decision-req-1", concat!("agent", "os"));

    assert_eq!(
        event.request_id.as_deref(),
        Some(expected_request_id.as_str())
    );
    assert!(!format!("{event:?}").contains("sk-"));
}

#[test]
fn host_fallback_event_projection_fixture_deserializes_for_persistence_sink() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        &format!(
            "{}_fallback_event_projection_fixture.json",
            concat!("agent", "os")
        ),
    ]);
    let event: LlmFallbackEvent = serde_json::from_str(&fixture).unwrap();

    let expected_request_id = format!("{}-model-run-req-1", concat!("agent", "os"));

    assert_eq!(
        event.request_id.as_deref(),
        Some(expected_request_id.as_str())
    );
    assert_eq!(event.route_id, "orchestrator-primary");
    assert_eq!(event.provider_id, "openai-primary");
    assert!(event.failure_kind.is_some());
    assert!(!format!("{event:?}").contains("sk-"));
}

#[test]
fn runtime_config_fixture_deserializes_and_validates() {
    let fixture = read_fixture(&["..", "..", "examples", "runtime_config_fixture.json"]);
    let config: LlmRuntimeConfig = serde_json::from_str(&fixture).unwrap();

    validate_runtime_config(&config).unwrap();
    assert_eq!(config.profiles[0].routes.len(), 3);
}

#[test]
fn host_runtime_config_projection_fixture_validates() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        &format!(
            "{}_runtime_config_projection_fixture.json",
            concat!("agent", "os")
        ),
    ]);
    let config: LlmRuntimeConfig = serde_json::from_str(&fixture).unwrap();

    validate_runtime_config(&config).unwrap();
    let expected_provider_id = format!("{}-openai-primary", concat!("agent", "os"));

    assert_eq!(config.providers[0].id, expected_provider_id);
    assert_eq!(config.profiles[0].id, "orchestrator_strong");
    assert_eq!(config.profiles[0].routes.len(), 2);
}

#[test]
fn zen_agent_runtime_config_projection_fixture_validates() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        &format!(
            "{}_runtime_config_projection_fixture.json",
            concat!("zen", "_agent")
        ),
    ]);
    let config: LlmRuntimeConfig = serde_json::from_str(&fixture).unwrap();

    validate_runtime_config(&config).unwrap();
    assert_eq!(config.providers[0].id, "zen-openai-active");
    assert_eq!(config.profiles[0].id, "active-provider-profile");
    assert!(config.profiles[0].required_capabilities.tool_calling);
}

#[test]
fn zen_agent_stream_text_events_fixture_deserializes() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        "zen_agent_stream_text_events_fixture.json",
    ]);
    let events: Vec<LlmStreamEvent> = serde_json::from_str(&fixture).unwrap();

    assert!(matches!(events.first(), Some(LlmStreamEvent::MessageStart)));
    assert!(events
        .iter()
        .any(|event| matches!(event, LlmStreamEvent::TextDelta(_))));
    assert!(events
        .iter()
        .any(|event| matches!(event, LlmStreamEvent::Usage(_))));
    assert!(events
        .iter()
        .any(|event| matches!(event, LlmStreamEvent::MessageEnd { .. })));
}

#[test]
fn zen_agent_stream_tool_call_events_fixture_round_trips_arguments() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        "zen_agent_stream_tool_call_events_fixture.json",
    ]);
    let events: Vec<LlmStreamEvent> = serde_json::from_str(&fixture).unwrap();

    assert!(matches!(events.first(), Some(LlmStreamEvent::MessageStart)));
    assert!(events
        .iter()
        .any(|event| matches!(event, LlmStreamEvent::ToolCallStart { .. })));
    assert!(events
        .iter()
        .any(|event| matches!(event, LlmStreamEvent::ToolCallEnd { .. })));
    assert!(events
        .iter()
        .any(|event| matches!(event, LlmStreamEvent::MessageEnd { .. })));

    let mut assembled = BTreeMap::<String, String>::new();
    for event in events {
        if let LlmStreamEvent::ToolCallArgumentsDelta { id, delta } = event {
            assembled.entry(id).or_default().push_str(&delta);
        }
    }

    assert_eq!(
        assembled.get("call-search-1").map(String::as_str),
        Some(r#"{"query":"taiyi llm"}"#)
    );
}

#[test]
fn zen_agent_stream_error_projection_fixture_deserializes_without_secrets() {
    let fixture = read_fixture(&[
        "..",
        "..",
        "examples",
        "zen_agent_stream_error_projection_fixture.json",
    ]);
    let value: serde_json::Value = serde_json::from_str(&fixture).unwrap();
    let error: LlmError = serde_json::from_value(value["error"].clone()).unwrap();
    let serialized = serde_json::to_string(&value).unwrap();

    assert_eq!(value["stream_phase"].as_str(), Some("after_visible_event"));
    assert!(format!("{error:?}").contains("Transient"));
    assert!(!serialized.contains("sk-"));
    assert!(!serialized.contains("Bearer "));
    assert!(!serialized.contains("x-api-key"));
}
