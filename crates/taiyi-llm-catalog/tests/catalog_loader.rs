use std::path::Path;

use taiyi_llm_catalog::{
    load_and_validate_model_catalog_json_file, load_model_catalog_json_file,
    parse_model_catalog_json, CatalogError, ProviderKind,
};

fn workspace_fixture(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(rel)
}

#[test]
fn parses_catalog_json_string() {
    let input = include_str!("../../../examples/catalog/openai_compatible.json");

    let catalog = parse_model_catalog_json(input).unwrap();

    assert_eq!(catalog.providers.len(), 1);
    assert_eq!(catalog.providers[0].provider_id, "openai");
    assert_eq!(
        catalog.providers[0].provider_kind,
        ProviderKind::OpenAiCompatible
    );
    assert_eq!(catalog.providers[0].models[0].model_id, "gpt-4o-mini");
}

#[test]
fn loads_catalog_json_file() {
    let catalog =
        load_model_catalog_json_file(workspace_fixture("examples/catalog/openai_compatible.json"))
            .unwrap();

    assert_eq!(catalog.providers[0].models.len(), 1);
}

#[test]
fn loads_and_validates_catalog_json_file() {
    let catalog = load_and_validate_model_catalog_json_file(workspace_fixture(
        "examples/catalog/openai_compatible.json",
    ))
    .unwrap();

    assert_eq!(catalog.providers[0].models.len(), 1);
}

#[test]
fn does_not_fallback_to_compile_time_workspace_path_for_relative_file() {
    let error =
        load_model_catalog_json_file("examples/catalog/openai_compatible.json").unwrap_err();

    assert!(matches!(error, CatalogError::ReadFile { .. }));
}

#[test]
fn parses_anthropic_fixture() {
    let catalog =
        parse_model_catalog_json(include_str!("../../../examples/catalog/anthropic.json")).unwrap();

    assert_eq!(catalog.providers[0].provider_kind, ProviderKind::Anthropic);
    assert!(!catalog.providers[0].models.is_empty());
}

#[test]
fn parses_ollama_static_fixture() {
    let catalog =
        parse_model_catalog_json(include_str!("../../../examples/catalog/ollama_static.json"))
            .unwrap();

    assert_eq!(catalog.providers[0].provider_kind, ProviderKind::Ollama);
    assert!(!catalog.providers[0].models.is_empty());
}

#[test]
fn fixture_models_include_bounded_cost_metadata() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    let model = catalog.model("openai", "gpt-4o-mini").unwrap();
    let cost = model.cost.as_ref().unwrap();

    assert_eq!(cost.effective_date, "2026-06-02");
    assert_eq!(cost.input_token_price.as_ref().unwrap().currency, "USD");
    assert_eq!(
        cost.input_token_price.as_ref().unwrap().unit,
        taiyi_llm_catalog::TokenPriceUnit::PerMillionTokens
    );
    assert!(cost.source.as_ref().unwrap().metadata.contains_key("scope"));
}

#[test]
fn rejects_unknown_provider_kind() {
    let input = r#"
{
  "providers": [
    {
      "provider_id": "bad",
      "display_name": "Bad",
      "provider_kind": "marketplace",
      "models": []
    }
  ]
}
"#;

    let error = parse_model_catalog_json(input).unwrap_err();

    assert!(error.to_string().contains("failed to parse catalog json"));
}
