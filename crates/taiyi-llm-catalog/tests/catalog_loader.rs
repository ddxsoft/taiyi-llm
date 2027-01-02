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

#[test]
fn loads_validates_and_prices_openai_responses_and_gemini_fixtures() {
    let responses_catalog = load_and_validate_model_catalog_json_file(workspace_fixture(
        "examples/catalog/openai_responses.json",
    ))
    .expect("valid openai_responses fixture");
    assert_eq!(
        responses_catalog.providers[0].provider_kind,
        ProviderKind::OpenAiResponses
    );

    let gemini_catalog = load_and_validate_model_catalog_json_file(workspace_fixture(
        "examples/catalog/gemini.json",
    ))
    .expect("valid gemini fixture");
    assert_eq!(
        gemini_catalog.providers[0].provider_kind,
        ProviderKind::Gemini
    );

    let req = taiyi_llm_catalog::CapabilityRequirement {
        needs_tools: true,
        needs_streaming: true,
        needs_json_mode: true,
        needs_structured_outputs: true,
        needs_reasoning: true,
        needs_prompt_caching: true,
        required_input_modalities: vec![
            taiyi_llm_catalog::ModelModality::Text,
            taiyi_llm_catalog::ModelModality::Image,
        ],
        needs_system_prompt: true,
        ..Default::default()
    };
    assert_eq!(
        responses_catalog
            .validate_model_capabilities("openai-responses", "gpt-5", &req)
            .unwrap(),
        taiyi_llm_catalog::CapabilityValidation::Supported
    );
    assert_eq!(
        gemini_catalog
            .validate_model_capabilities("gemini", "gemini-2.5-pro", &req)
            .unwrap(),
        taiyi_llm_catalog::CapabilityValidation::Supported
    );

    // Granular pricing math verification (1M tokens each)
    let usage = taiyi_llm_core::LlmUsage {
        input_tokens: Some(2_000_000),
        cached_input_tokens: Some(1_000_000),
        output_tokens: Some(2_000_000),
        reasoning_tokens: Some(1_000_000),
        total_tokens: Some(4_000_000),
        ..Default::default()
    };
    let resp_cost = responses_catalog
        .estimate_model_cost("openai-responses", "gpt-5", Some(&usage))
        .unwrap();
    // 1M non-cached (1250) + 1M cached (125) + 1M non-reasoning output (10000) + 1M reasoning (10000) = 21375
    assert_eq!(resp_cost.input_cost_microunits, 1250);
    assert_eq!(resp_cost.cached_input_cost_microunits, 125);
    assert_eq!(resp_cost.output_cost_microunits, 10_000);
    assert_eq!(resp_cost.reasoning_cost_microunits, 10_000);
    assert_eq!(resp_cost.total_cost_microunits, 21_375);

    let gem_cost = gemini_catalog
        .estimate_model_cost("gemini", "gemini-2.5-pro", Some(&usage))
        .unwrap();
    // 1M non-cached (1250) + 1M cached (310) + 1M non-reasoning output (10000) + 1M reasoning (10000) = 21560
    assert_eq!(gem_cost.total_cost_microunits, 21_560);

    // Alias deserialization & canonical serialization for all 6 variants
    let alias_doc = parse_model_catalog_json(
        r#"{
          "providers": [{
            "provider_id": "openai-resp-alias",
            "display_name": "OpenAI Responses Alias",
            "provider_kind": "openai_responses",
            "models": []
          }]
        }"#,
    )
    .expect("alias provider_kind in full document");
    assert_eq!(
        alias_doc.providers[0].provider_kind,
        ProviderKind::OpenAiResponses
    );

    for (kind, canonical) in [
        (ProviderKind::OpenAiCompatible, "\"open_ai_compatible\""),
        (ProviderKind::OpenAiResponses, "\"open_ai_responses\""),
        (ProviderKind::Anthropic, "\"anthropic\""),
        (ProviderKind::Gemini, "\"gemini\""),
        (ProviderKind::Ollama, "\"ollama\""),
        (ProviderKind::Static, "\"static\""),
    ] {
        assert_eq!(serde_json::to_string(&kind).unwrap(), canonical);
        assert_eq!(
            serde_json::from_str::<ProviderKind>(canonical).unwrap(),
            kind
        );
    }
}
