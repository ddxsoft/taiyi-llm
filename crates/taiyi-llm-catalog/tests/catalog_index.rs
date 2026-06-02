use taiyi_llm_catalog::{parse_model_catalog_json, CatalogError};

#[test]
fn finds_provider_by_id() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();

    let provider = catalog.provider("openai").unwrap();

    assert_eq!(provider.display_name, "OpenAI");
}

#[test]
fn finds_model_by_provider_and_model_id() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();

    let model = catalog.model("openai", "gpt-4o-mini").unwrap();

    assert_eq!(model.context_window_tokens, Some(128_000));
}

#[test]
fn unknown_model_returns_stable_error() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();

    let error = catalog.model("openai", "missing").unwrap_err();

    assert!(matches!(
        error,
        CatalogError::UnknownModelId { ref provider_id, ref model_id }
            if provider_id == "openai" && model_id == "missing"
    ));
}
