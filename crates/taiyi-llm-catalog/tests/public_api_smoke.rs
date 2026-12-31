use taiyi_llm_catalog::{
    validate_model_capabilities, CapabilityRequirement, CapabilityValidation, CatalogSource,
    ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelModality, ProviderCatalogEntry,
    ProviderKind, UnsupportedCapabilityReason,
};

#[test]
fn catalog_public_api_is_importable() {
    let source = CatalogSource {
        name: "taiyi-fixture".to_string(),
        effective_date: Some("2026-06-02".to_string()),
        url: None,
        metadata: Default::default(),
    };

    let model = ModelCatalogEntry {
        provider_id: "openai".to_string(),
        model_id: "gpt-4o-mini".to_string(),
        display_name: "GPT-4o mini".to_string(),
        context_window_tokens: Some(128_000),
        max_output_tokens: Some(16_384),
        input_modalities: vec![ModelModality::Text],
        output_modalities: vec![ModelModality::Text],
        capabilities: ModelCapabilities {
            supports_tools: true,
            supports_streaming: true,
            supports_json_mode: true,
            supports_vision: false,
            supports_image_input: false,
            supports_audio_input: false,
            supports_file_input: false,
            supports_system_prompt: true,
            ..Default::default()
        },
        cost: None,
        source: Some(source.clone()),
        metadata: Default::default(),
    };

    let catalog = ModelCatalog {
        providers: vec![ProviderCatalogEntry {
            provider_id: "openai".to_string(),
            display_name: "OpenAI".to_string(),
            provider_kind: ProviderKind::OpenAiCompatible,
            source: Some(source),
            models: vec![model],
            metadata: Default::default(),
        }],
    };

    assert_eq!(catalog.providers[0].provider_id, "openai");
    assert_eq!(catalog.providers[0].models[0].model_id, "gpt-4o-mini");
}

#[test]
fn capability_validation_public_api_is_importable() {
    let catalog = taiyi_llm_catalog::parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    let model = catalog.model("openai", "gpt-4o-mini").unwrap();

    let requirement = CapabilityRequirement {
        needs_tools: true,
        needs_streaming: true,
        needs_json_mode: true,
        estimated_context_tokens: Some(4096),
        required_input_modalities: vec![taiyi_llm_catalog::ModelModality::Text],
        required_output_modalities: vec![taiyi_llm_catalog::ModelModality::Text],
        needs_system_prompt: true,
        ..Default::default()
    };

    assert_eq!(
        validate_model_capabilities(model, &requirement),
        CapabilityValidation::Supported
    );

    let unsupported = catalog
        .validate_model_capabilities(
            "openai",
            "gpt-4o-mini",
            &CapabilityRequirement {
                needs_tools: false,
                needs_streaming: false,
                needs_json_mode: false,
                estimated_context_tokens: Some(129_000),
                required_input_modalities: vec![],
                required_output_modalities: vec![],
                needs_system_prompt: false,
                ..Default::default()
            },
        )
        .unwrap();

    assert!(matches!(
        unsupported,
        CapabilityValidation::Unsupported { ref reasons }
            if reasons.contains(&UnsupportedCapabilityReason::ContextWindowExceeded {
                requested_tokens: 129_000,
                context_window_tokens: 128_000,
            })
    ));
}
