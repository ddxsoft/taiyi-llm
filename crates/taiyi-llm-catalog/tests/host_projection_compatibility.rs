use serde_json::Value;
use taiyi_llm_catalog::{parse_model_catalog_json, CapabilityRequirement};

fn assert_projection_routes_resolve(fixture: &str, catalog_fixture: &str) {
    let projection: Value = serde_json::from_str(fixture).unwrap();
    let catalog = parse_model_catalog_json(catalog_fixture).unwrap();

    for route in projection["routes"].as_array().unwrap() {
        let provider_id = route["provider_id"].as_str().unwrap();
        let model_id = route["model_id"].as_str().unwrap();
        let required = &route["required_capabilities"];
        let validation = catalog
            .validate_model_capabilities(
                provider_id,
                model_id,
                &CapabilityRequirement {
                    needs_tools: required["tools"].as_bool().unwrap_or(false),
                    needs_streaming: required["streaming"].as_bool().unwrap_or(false),
                    needs_json_mode: required["json_mode"].as_bool().unwrap_or(false),
                    ..Default::default()
                },
            )
            .unwrap();

        assert_eq!(
            validation,
            taiyi_llm_catalog::CapabilityValidation::Supported
        );
    }
}

#[test]
fn agentos_projection_routes_resolve_to_catalog_models() {
    assert_projection_routes_resolve(
        include_str!("../../../examples/agentos_catalog_route_projection_fixture.json"),
        include_str!("../../../examples/catalog/openai_compatible.json"),
    );
}

#[test]
fn zen_agent_projection_routes_resolve_to_catalog_models() {
    assert_projection_routes_resolve(
        include_str!("../../../examples/zen_agent_catalog_route_projection_fixture.json"),
        include_str!("../../../examples/catalog/anthropic.json"),
    );
}

#[test]
fn projection_fixtures_keep_host_owned_fields_outside_catalog() {
    let agentos: Value = serde_json::from_str(include_str!(
        "../../../examples/agentos_catalog_route_projection_fixture.json"
    ))
    .unwrap();
    let zen: Value = serde_json::from_str(include_str!(
        "../../../examples/zen_agent_catalog_route_projection_fixture.json"
    ))
    .unwrap();

    assert!(!agentos["host_owned_fields"].as_array().unwrap().is_empty());
    assert!(!zen["host_owned_fields"].as_array().unwrap().is_empty());
}
