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
