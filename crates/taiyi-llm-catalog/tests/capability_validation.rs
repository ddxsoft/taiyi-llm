use taiyi_llm_catalog::{
    parse_model_catalog_json, validate_model_capabilities, CapabilityRequirement,
    CapabilityValidation, UnsupportedCapabilityReason,
};

fn openai_model() -> taiyi_llm_catalog::ModelCatalogEntry {
    parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap()
    .model("openai", "gpt-4o-mini")
    .unwrap()
    .clone()
}

fn ollama_model() -> taiyi_llm_catalog::ModelCatalogEntry {
    parse_model_catalog_json(include_str!(
        "../../../examples/catalog/ollama_static.json"
    ))
    .unwrap()
    .model("ollama", "llama3.1")
    .unwrap()
    .clone()
}

#[test]
fn supports_tools_streaming_json_and_system_prompt_when_flags_match() {
    let model = openai_model();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            needs_tools: true,
            needs_streaming: true,
            needs_json_mode: true,
            needs_system_prompt: true,
            ..Default::default()
        },
    );

    assert_eq!(validation, CapabilityValidation::Supported);
}

#[test]
fn rejects_required_tools_when_model_does_not_support_tools() {
    let model = ollama_model();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            needs_tools: true,
            ..Default::default()
        },
    );

    assert!(matches!(
        validation,
        CapabilityValidation::Unsupported { ref reasons }
            if reasons == &vec![UnsupportedCapabilityReason::ToolsUnsupported]
    ));
}

#[test]
fn rejects_required_json_mode_when_model_does_not_support_json_mode() {
    let model = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/anthropic.json"
    ))
    .unwrap()
    .model("anthropic", "claude-3-5-sonnet-latest")
    .unwrap()
    .clone();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            needs_json_mode: true,
            ..Default::default()
        },
    );

    assert!(matches!(
        validation,
        CapabilityValidation::Unsupported { ref reasons }
            if reasons == &vec![UnsupportedCapabilityReason::JsonModeUnsupported]
    ));
}

#[test]
fn accepts_context_tokens_inside_model_window() {
    let model = openai_model();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            estimated_context_tokens: Some(128_000),
            ..Default::default()
        },
    );

    assert_eq!(validation, CapabilityValidation::Supported);
}

#[test]
fn rejects_context_tokens_above_model_window() {
    let model = openai_model();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            estimated_context_tokens: Some(128_001),
            ..Default::default()
        },
    );

    assert!(matches!(
        validation,
        CapabilityValidation::Unsupported { ref reasons }
            if reasons == &vec![UnsupportedCapabilityReason::ContextWindowExceeded {
                requested_tokens: 128_001,
                context_window_tokens: 128_000,
            }]
    ));
}

#[test]
fn rejects_estimated_context_when_model_window_is_unknown() {
    let mut model = openai_model();
    model.context_window_tokens = None;

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            estimated_context_tokens: Some(1000),
            ..Default::default()
        },
    );

    assert!(matches!(
        validation,
        CapabilityValidation::Unsupported { ref reasons }
            if reasons == &vec![UnsupportedCapabilityReason::ContextWindowUnknown {
                requested_tokens: 1000,
            }]
    ));
}
