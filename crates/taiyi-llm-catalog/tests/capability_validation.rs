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
    parse_model_catalog_json(include_str!("../../../examples/catalog/ollama_static.json"))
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
    let model = parse_model_catalog_json(include_str!("../../../examples/catalog/anthropic.json"))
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

#[test]
fn accepts_image_input_when_model_supports_image_modality() {
    let model = parse_model_catalog_json(include_str!("../../../examples/catalog/anthropic.json"))
        .unwrap()
        .model("anthropic", "claude-3-5-sonnet-latest")
        .unwrap()
        .clone();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            required_input_modalities: vec![
                taiyi_llm_catalog::ModelModality::Text,
                taiyi_llm_catalog::ModelModality::Image,
            ],
            required_output_modalities: vec![taiyi_llm_catalog::ModelModality::Text],
            ..Default::default()
        },
    );

    assert_eq!(validation, CapabilityValidation::Supported);
}

#[test]
fn rejects_missing_input_modality() {
    let model = openai_model();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            required_input_modalities: vec![taiyi_llm_catalog::ModelModality::Image],
            ..Default::default()
        },
    );

    assert!(matches!(
        validation,
        CapabilityValidation::Unsupported { ref reasons }
            if reasons == &vec![UnsupportedCapabilityReason::InputModalityUnsupported {
                modality: taiyi_llm_catalog::ModelModality::Image,
            }]
    ));
}

#[test]
fn rejects_missing_output_modality() {
    let model = openai_model();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            required_output_modalities: vec![taiyi_llm_catalog::ModelModality::Image],
            ..Default::default()
        },
    );

    assert!(matches!(
        validation,
        CapabilityValidation::Unsupported { ref reasons }
            if reasons == &vec![UnsupportedCapabilityReason::OutputModalityUnsupported {
                modality: taiyi_llm_catalog::ModelModality::Image,
            }]
    ));
}

#[test]
fn fixture_flags_expose_vision_image_audio_and_file_capabilities() {
    let anthropic =
        parse_model_catalog_json(include_str!("../../../examples/catalog/anthropic.json"))
            .unwrap()
            .model("anthropic", "claude-3-5-sonnet-latest")
            .unwrap()
            .clone();
    let openai = openai_model();
    let ollama = ollama_model();

    assert!(anthropic.capabilities.supports_vision);
    assert!(anthropic.capabilities.supports_image_input);
    assert!(!anthropic.capabilities.supports_audio_input);
    assert!(!anthropic.capabilities.supports_file_input);

    assert!(!openai.capabilities.supports_vision);
    assert!(!openai.capabilities.supports_audio_input);
    assert!(!ollama.capabilities.supports_file_input);
}

#[test]
fn returns_all_provider_neutral_unsupported_reasons() {
    let model = ollama_model();

    let validation = validate_model_capabilities(
        &model,
        &CapabilityRequirement {
            needs_tools: true,
            estimated_context_tokens: Some(128_001),
            required_input_modalities: vec![taiyi_llm_catalog::ModelModality::Image],
            required_output_modalities: vec![taiyi_llm_catalog::ModelModality::Image],
            ..Default::default()
        },
    );

    assert!(matches!(
        validation,
        CapabilityValidation::Unsupported { ref reasons }
            if reasons == &vec![
                UnsupportedCapabilityReason::ToolsUnsupported,
                UnsupportedCapabilityReason::ContextWindowExceeded {
                    requested_tokens: 128_001,
                    context_window_tokens: 128_000,
                },
                UnsupportedCapabilityReason::InputModalityUnsupported {
                    modality: taiyi_llm_catalog::ModelModality::Image,
                },
                UnsupportedCapabilityReason::OutputModalityUnsupported {
                    modality: taiyi_llm_catalog::ModelModality::Image,
                },
            ]
    ));
}

#[test]
fn catalog_validates_capabilities_by_provider_and_model_id() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();

    let validation = catalog
        .validate_model_capabilities(
            "openai",
            "gpt-4o-mini",
            &CapabilityRequirement {
                needs_streaming: true,
                required_input_modalities: vec![taiyi_llm_catalog::ModelModality::Text],
                ..Default::default()
            },
        )
        .unwrap();

    assert_eq!(validation, CapabilityValidation::Supported);
}

#[test]
fn catalog_capability_validation_preserves_unknown_model_error() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();

    let error = catalog
        .validate_model_capabilities("openai", "missing", &CapabilityRequirement::default())
        .unwrap_err();

    assert!(matches!(
        error,
        taiyi_llm_catalog::CatalogError::UnknownModelId { ref provider_id, ref model_id }
            if provider_id == "openai" && model_id == "missing"
    ));
}

#[test]
fn validates_v050_structured_outputs_reasoning_and_prompt_caching_capabilities() {
    let mut model = openai_model();
    assert!(!model.capabilities.supports_structured_outputs);
    assert!(!model.capabilities.supports_reasoning);
    assert!(!model.capabilities.supports_prompt_caching);

    let req = CapabilityRequirement {
        needs_structured_outputs: true,
        needs_reasoning: true,
        needs_prompt_caching: true,
        ..Default::default()
    };
    let rejected = validate_model_capabilities(&model, &req);
    assert_eq!(
        rejected,
        CapabilityValidation::Unsupported {
            reasons: vec![
                UnsupportedCapabilityReason::StructuredOutputsUnsupported,
                UnsupportedCapabilityReason::ReasoningUnsupported,
                UnsupportedCapabilityReason::PromptCachingUnsupported,
            ]
        }
    );

    model.capabilities.supports_structured_outputs = true;
    model.capabilities.supports_reasoning = true;
    model.capabilities.supports_prompt_caching = true;
    assert_eq!(
        validate_model_capabilities(&model, &req),
        CapabilityValidation::Supported
    );
}
