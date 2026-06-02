use taiyi_llm_catalog::{
    parse_model_catalog_json, select_catalog_routes, CapabilityRequirement, CapabilityValidation,
    RouteSelectionCandidate, RouteSelectionRejectedRoute, RouteSelectionRequest,
    UnsupportedCapabilityReason,
};
use taiyi_llm_reliable::LlmRoute;

#[test]
fn route_selection_api_types_are_public() {
    let route = LlmRoute::new("primary", "openai", "gpt-4o-mini");
    let request = RouteSelectionRequest {
        routes: vec![route.clone()],
        requirement: CapabilityRequirement::default(),
        usage: None,
        order_by_estimated_cost: false,
    };
    let candidate = RouteSelectionCandidate {
        route,
        estimated_cost: None,
    };

    assert_eq!(request.routes.len(), 1);
    assert_eq!(candidate.route.route_id, "primary");
}

#[test]
fn filters_routes_that_do_not_support_required_capabilities() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/ollama_static.json"
    ))
    .unwrap();
    let request = RouteSelectionRequest {
        routes: vec![LlmRoute::new("local", "ollama", "llama3.1")],
        requirement: CapabilityRequirement {
            needs_tools: true,
            ..Default::default()
        },
        usage: None,
        order_by_estimated_cost: false,
    };

    let selection = select_catalog_routes(&catalog, request).unwrap();

    assert!(selection.supported.is_empty());
    assert!(matches!(
        selection.rejected.as_slice(),
        [RouteSelectionRejectedRoute {
            route_id,
            provider_id,
            model,
            reason: CapabilityValidation::Unsupported { ref reasons },
        }] if route_id == "local"
            && provider_id == "ollama"
            && model == "llama3.1"
            && reasons == &vec![UnsupportedCapabilityReason::ToolsUnsupported]
    ));
}
