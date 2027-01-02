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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
        }),
        order_by_estimated_cost: true,
    };

    let selection = select_catalog_routes(&catalog, request).unwrap();

    assert_eq!(selection.supported.len(), 1);
    assert_eq!(selection.supported[0].route.route_id, "local");
    assert!(selection.supported[0].estimated_cost.is_none());
    assert!(selection.rejected.is_empty());
}

#[test]
fn filters_v050_capabilities_and_orders_routes_by_cached_and_reasoning_breakdown_cost() {
    let mut catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    // Clone base model into three variants:
    // - m_no_cap: missing structured_outputs/reasoning/prompt_caching -> rejected
    // - m_high_base_cheap_cache: higher base input price (2M), very cheap cached read (100k) -> cheaper with 90% cache hit
    // - m_low_base_no_cache_discount: lower base input price (1M), no cache discount -> more expensive with 90% cache hit
    let base = catalog.providers[0].models[0].clone();

    let mut m_no_cap = base.clone();
    m_no_cap.model_id = "m-no-cap".to_string();

    let mut m_high_base_cheap_cache = base.clone();
    m_high_base_cheap_cache.model_id = "m-cheap-cache".to_string();
    m_high_base_cheap_cache
        .capabilities
        .supports_structured_outputs = true;
    m_high_base_cheap_cache.capabilities.supports_reasoning = true;
    m_high_base_cheap_cache.capabilities.supports_prompt_caching = true;
    m_high_base_cheap_cache.cost = Some(taiyi_llm_catalog::ModelCost {
        input_token_price: Some(taiyi_llm_catalog::TokenPrice {
            amount_microunits: 2_000_000,
            currency: "USD".to_string(),
            unit: taiyi_llm_catalog::TokenPriceUnit::PerMillionTokens,
        }),
        cached_input_token_price: Some(taiyi_llm_catalog::TokenPrice {
            amount_microunits: 100_000,
            currency: "USD".to_string(),
            unit: taiyi_llm_catalog::TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(taiyi_llm_catalog::TokenPrice {
            amount_microunits: 2_000_000,
            currency: "USD".to_string(),
            unit: taiyi_llm_catalog::TokenPriceUnit::PerMillionTokens,
        }),
        reasoning_token_price: Some(taiyi_llm_catalog::TokenPrice {
            amount_microunits: 500_000,
            currency: "USD".to_string(),
            unit: taiyi_llm_catalog::TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-12-31".to_string(),
        ..Default::default()
    });

    let mut m_low_base = base;
    m_low_base.model_id = "m-low-base".to_string();
    m_low_base.capabilities.supports_structured_outputs = true;
    m_low_base.capabilities.supports_reasoning = true;
    m_low_base.capabilities.supports_prompt_caching = true;
    m_low_base.cost = Some(taiyi_llm_catalog::ModelCost {
        input_token_price: Some(taiyi_llm_catalog::TokenPrice {
            amount_microunits: 1_000_000,
            currency: "USD".to_string(),
            unit: taiyi_llm_catalog::TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(taiyi_llm_catalog::TokenPrice {
            amount_microunits: 2_000_000,
            currency: "USD".to_string(),
            unit: taiyi_llm_catalog::TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-12-31".to_string(),
        ..Default::default()
    });

    catalog.providers[0].models = vec![m_no_cap, m_low_base, m_high_base_cheap_cache];

    let request = RouteSelectionRequest {
        routes: vec![
            LlmRoute::new("no-cap", "openai", "m-no-cap"),
            LlmRoute::new("low-base", "openai", "m-low-base"),
            LlmRoute::new("cheap-cache", "openai", "m-cheap-cache"),
        ],
        requirement: CapabilityRequirement {
            needs_structured_outputs: true,
            needs_reasoning: true,
            needs_prompt_caching: true,
            ..Default::default()
        },
        usage: Some(taiyi_llm_core::LlmUsage {
            input_tokens: Some(1_000_000),
            cached_input_tokens: Some(900_000),
            output_tokens: Some(1_000_000),
            reasoning_tokens: Some(500_000),
            ..Default::default()
        }),
        order_by_estimated_cost: true,
    };

    let selection = select_catalog_routes(&catalog, request).unwrap();
    assert_eq!(selection.rejected.len(), 1);
    assert_eq!(selection.rejected[0].route_id, "no-cap");
    assert_eq!(selection.supported.len(), 2);
    // cheap-cache: 100k*2 + 900k*0.1 + 500k*2 + 500k*0.5 = 200k + 90k + 1000k + 250k = 1_540_000
    // low-base:    1M*1 + 1M*2 = 3_000_000
    assert_eq!(selection.supported[0].route.route_id, "cheap-cache");
    assert_eq!(
        selection.supported[0]
            .estimated_cost
            .as_ref()
            .unwrap()
            .total_cost_microunits,
        1_540_000
    );
    assert_eq!(selection.supported[1].route.route_id, "low-base");
    assert_eq!(
        selection.supported[1]
            .estimated_cost
            .as_ref()
            .unwrap()
            .total_cost_microunits,
        3_000_000
    );
}

#[test]
fn selects_and_orders_openai_responses_and_gemini_example_fixtures_by_granular_cost() {
    let mut merged = taiyi_llm_catalog::parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    merged.providers.extend(
        taiyi_llm_catalog::parse_model_catalog_json(include_str!(
            "../../../examples/catalog/openai_responses.json"
        ))
        .unwrap()
        .providers,
    );
    merged.providers.extend(
        taiyi_llm_catalog::parse_model_catalog_json(include_str!(
            "../../../examples/catalog/gemini.json"
        ))
        .unwrap()
        .providers,
    );
    taiyi_llm_catalog::validate_model_catalog(&merged).unwrap();

    let selection = select_catalog_routes(
        &merged,
        RouteSelectionRequest {
            routes: vec![
                taiyi_llm_reliable::LlmRoute {
                    route_id: "openai-chat".into(),
                    provider_id: "openai".into(),
                    model: "gpt-4o-mini".into(),
                    credential_pool: None,
                },
                taiyi_llm_reliable::LlmRoute {
                    route_id: "gemini-native".into(),
                    provider_id: "gemini".into(),
                    model: "gemini-2.5-pro".into(),
                    credential_pool: None,
                },
                taiyi_llm_reliable::LlmRoute {
                    route_id: "openai-responses".into(),
                    provider_id: "openai-responses".into(),
                    model: "gpt-5".into(),
                    credential_pool: None,
                },
            ],
            requirement: CapabilityRequirement {
                needs_tools: true,
                needs_streaming: true,
                needs_structured_outputs: true,
                needs_reasoning: true,
                needs_prompt_caching: true,
                required_input_modalities: vec![
                    taiyi_llm_catalog::ModelModality::Text,
                    taiyi_llm_catalog::ModelModality::Image,
                ],
                ..Default::default()
            },
            usage: Some(taiyi_llm_core::LlmUsage {
                input_tokens: Some(2_000_000),
                cached_input_tokens: Some(1_000_000),
                output_tokens: Some(2_000_000),
                reasoning_tokens: Some(1_000_000),
                total_tokens: Some(4_000_000),
                ..Default::default()
            }),
            order_by_estimated_cost: true,
        },
    )
    .unwrap();

    assert_eq!(selection.rejected.len(), 1);
    assert_eq!(selection.rejected[0].route_id, "openai-chat");
    assert_eq!(selection.supported.len(), 2);
    assert_eq!(selection.supported[0].route.route_id, "openai-responses");
    assert_eq!(
        selection.supported[0]
            .estimated_cost
            .as_ref()
            .unwrap()
            .total_cost_microunits,
        21_375
    );
    assert_eq!(selection.supported[1].route.route_id, "gemini-native");
    assert_eq!(
        selection.supported[1]
            .estimated_cost
            .as_ref()
            .unwrap()
            .total_cost_microunits,
        21_560
    );
}
