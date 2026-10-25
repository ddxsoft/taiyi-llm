use taiyi_llm_catalog::{
    parse_model_catalog_json, select_catalog_routes, CapabilityRequirement, CapabilityValidation,
    RouteSelectionCandidate, RouteSelectionRejectedRoute, RouteSelectionRequest,
    UnsupportedCapabilityReason,
};
use taiyi_llm_reliable::LlmRoute;

#[test]
fn mixed_currency_cost_ordering_is_rejected_but_explicit_order_is_preserved() {
    let mut catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    let other = parse_model_catalog_json(
        &include_str!("../../../examples/catalog/anthropic.json").replace("USD", "CNY"),
    )
    .unwrap();
    catalog.providers.extend(other.providers);
    let mut request = RouteSelectionRequest {
        routes: vec![
            LlmRoute::new("first", "anthropic", "claude-3-5-sonnet-latest"),
            LlmRoute::new("second", "openai", "gpt-4o-mini"),
        ],
        requirement: CapabilityRequirement::default(),
        usage: Some(taiyi_llm_core::LlmUsage {
            input_tokens: Some(1000),
            output_tokens: Some(1000),
            total_tokens: Some(2000),
        }),
        order_by_estimated_cost: false,
    };
    let selection = select_catalog_routes(&catalog, request.clone()).unwrap();
    assert_eq!(
        selection
            .supported
            .iter()
            .map(|r| r.route.route_id.as_str())
            .collect::<Vec<_>>(),
        vec!["first", "second"]
    );
    request.order_by_estimated_cost = true;
    assert!(matches!(
        select_catalog_routes(&catalog, request),
        Err(taiyi_llm_catalog::RouteSelectionError::Cost(
            taiyi_llm_catalog::CostEstimationError::MixedCurrency { .. }
        ))
    ));
}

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
fn records_unknown_model_as_rejected_route_without_stopping_selection() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    let request = RouteSelectionRequest {
        routes: vec![
            LlmRoute::new("missing", "openai", "missing-model"),
            LlmRoute::new("primary", "openai", "gpt-4o-mini"),
        ],
        requirement: CapabilityRequirement::default(),
        usage: None,
        order_by_estimated_cost: false,
    };

    let selection = select_catalog_routes(&catalog, request).unwrap();

    assert_eq!(selection.supported.len(), 1);
    assert_eq!(selection.supported[0].route.route_id, "primary");
    assert!(matches!(
        selection.rejected.as_slice(),
        [RouteSelectionRejectedRoute {
            route_id,
            provider_id,
            model,
            reason: taiyi_llm_catalog::RouteSelectionRejectionReason::Catalog(
                taiyi_llm_catalog::CatalogError::UnknownModelId { .. }
            ),
        }] if route_id == "missing" && provider_id == "openai" && model == "missing-model"
    ));
}

#[test]
fn filters_routes_that_do_not_support_required_capabilities() {
    let catalog =
        parse_model_catalog_json(include_str!("../../../examples/catalog/ollama_static.json"))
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
            reason: taiyi_llm_catalog::RouteSelectionRejectionReason::UnsupportedCapabilities(
                CapabilityValidation::Unsupported { ref reasons },
            ),
        }] if route_id == "local"
            && provider_id == "ollama"
            && model == "llama3.1"
            && reasons == &vec![UnsupportedCapabilityReason::ToolsUnsupported]
    ));
}

#[test]
fn orders_supported_routes_by_estimated_total_cost_when_requested() {
    let mut openai = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    let anthropic =
        parse_model_catalog_json(include_str!("../../../examples/catalog/anthropic.json")).unwrap();
    openai.providers.extend(anthropic.providers);

    let request = RouteSelectionRequest {
        routes: vec![
            LlmRoute::new("expensive", "anthropic", "claude-3-5-sonnet-latest"),
            LlmRoute::new("cheap", "openai", "gpt-4o-mini"),
        ],
        requirement: CapabilityRequirement {
            needs_tools: true,
            needs_streaming: true,
            ..Default::default()
        },
        usage: Some(taiyi_llm_core::LlmUsage {
            input_tokens: Some(1_000_000),
            output_tokens: Some(1_000_000),
            total_tokens: Some(2_000_000),
        }),
        order_by_estimated_cost: true,
    };

    let selection = select_catalog_routes(&openai, request).unwrap();

    assert_eq!(selection.supported.len(), 2);
    assert_eq!(selection.supported[0].route.route_id, "cheap");
    assert_eq!(selection.supported[1].route.route_id, "expensive");
    assert!(
        selection.supported[0]
            .estimated_cost
            .as_ref()
            .unwrap()
            .total_cost_microunits
            < selection.supported[1]
                .estimated_cost
                .as_ref()
                .unwrap()
                .total_cost_microunits
    );
}

#[test]
fn keeps_supported_route_without_price_metadata_when_cost_ordering_is_enabled() {
    let catalog =
        parse_model_catalog_json(include_str!("../../../examples/catalog/ollama_static.json"))
            .unwrap();
    let request = RouteSelectionRequest {
        routes: vec![LlmRoute::new("local", "ollama", "llama3.1")],
        requirement: CapabilityRequirement {
            needs_streaming: true,
            needs_json_mode: true,
            ..Default::default()
        },
        usage: Some(taiyi_llm_core::LlmUsage {
            input_tokens: Some(1000),
            output_tokens: Some(1000),
            total_tokens: Some(2000),
        }),
        order_by_estimated_cost: true,
    };

    let selection = select_catalog_routes(&catalog, request).unwrap();

    assert_eq!(selection.supported.len(), 1);
    assert_eq!(selection.supported[0].route.route_id, "local");
    assert!(selection.supported[0].estimated_cost.is_none());
    assert!(selection.rejected.is_empty());
}
