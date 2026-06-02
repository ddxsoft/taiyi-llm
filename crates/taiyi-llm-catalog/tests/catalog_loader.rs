use taiyi_llm_catalog::{load_model_catalog_json_file, parse_model_catalog_json, ProviderKind};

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
    let catalog = load_model_catalog_json_file("examples/catalog/openai_compatible.json").unwrap();

    assert_eq!(catalog.providers[0].models.len(), 1);
}

#[test]
fn parses_anthropic_fixture() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/anthropic.json"
    ))
    .unwrap();

    assert_eq!(catalog.providers[0].provider_kind, ProviderKind::Anthropic);
    assert!(!catalog.providers[0].models.is_empty());
}

#[test]
fn parses_ollama_static_fixture() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/ollama_static.json"
    ))
    .unwrap();

    assert_eq!(catalog.providers[0].provider_kind, ProviderKind::Ollama);
    assert!(!catalog.providers[0].models.is_empty());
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
