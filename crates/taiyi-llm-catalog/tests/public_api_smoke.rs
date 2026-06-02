use taiyi_llm_catalog::{
    CatalogSource, ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelModality,
    ProviderCatalogEntry, ProviderKind,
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
        },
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
