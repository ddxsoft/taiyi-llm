use taiyi_llm_catalog::{
    CapabilityRequirement, RouteSelectionCandidate, RouteSelectionRequest,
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
