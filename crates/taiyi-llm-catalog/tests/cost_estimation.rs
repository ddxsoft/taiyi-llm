use taiyi_llm_catalog::{
    estimate_model_cost, parse_model_catalog_json, CostEstimate, CostEstimationError, ModelCost,
    TokenPrice, TokenPriceUnit,
};
use taiyi_llm_core::LlmUsage;

#[test]
fn cost_api_types_are_public() {
    let cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: 150,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: 600,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-06-02".to_string(),
        source: None,
        ..Default::default()
    };

    let estimate = CostEstimate {
        input_cost_microunits: 0,
        output_cost_microunits: 0,
        total_cost_microunits: 0,
        currency: "USD".to_string(),
        effective_date: cost.effective_date.clone(),
        source: cost.source.clone(),
        ..Default::default()
    };

    assert_eq!(estimate.currency, "USD");
    assert!(matches!(
        CostEstimationError::MissingUsage,
        CostEstimationError::MissingUsage
    ));
}

#[test]
fn estimates_cost_from_input_and_output_usage() {
    let cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: 150,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: 600,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-06-02".to_string(),
        source: None,
        ..Default::default()
    };
    let usage = LlmUsage {
        input_tokens: Some(1_000_000),
        output_tokens: Some(500_000),
        total_tokens: Some(1_500_000),
        ..Default::default()
    };

    let estimate = estimate_model_cost(&cost, Some(&usage)).unwrap();

    assert_eq!(estimate.input_cost_microunits, 150);
    assert_eq!(estimate.output_cost_microunits, 300);
    assert_eq!(estimate.total_cost_microunits, 450);
    assert_eq!(estimate.currency, "USD");
}

#[test]
fn rejects_missing_usage() {
    let cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: 150,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: 600,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-06-02".to_string(),
        source: None,
        ..Default::default()
    };

    let error = estimate_model_cost(&cost, None).unwrap_err();

    assert_eq!(error, CostEstimationError::MissingUsage);
}

#[test]
fn rejects_missing_input_tokens() {
    let cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: 150,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: 600,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-06-02".to_string(),
        source: None,
        ..Default::default()
    };
    let usage = LlmUsage {
        input_tokens: None,
        output_tokens: Some(10),
        total_tokens: None,
        ..Default::default()
    };

    let error = estimate_model_cost(&cost, Some(&usage)).unwrap_err();

    assert_eq!(
        error,
        CostEstimationError::MissingUsageTokens {
            field: "input_tokens"
        }
    );
}

#[test]
fn catalog_estimates_cost_by_provider_and_model_id() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    let usage = LlmUsage {
        input_tokens: Some(1_000_000),
        output_tokens: Some(1_000_000),
        total_tokens: Some(2_000_000),
        ..Default::default()
    };

    let estimate = catalog
        .estimate_model_cost("openai", "gpt-4o-mini", Some(&usage))
        .unwrap();

    assert_eq!(estimate.currency, "USD");
    assert!(estimate.total_cost_microunits > 0);
}

#[test]
fn catalog_cost_estimation_preserves_unknown_model_error() {
    let catalog = parse_model_catalog_json(include_str!(
        "../../../examples/catalog/openai_compatible.json"
    ))
    .unwrap();
    let usage = LlmUsage {
        input_tokens: Some(1),
        output_tokens: Some(1),
        total_tokens: Some(2),
        ..Default::default()
    };

    let error = catalog
        .estimate_model_cost("openai", "missing", Some(&usage))
        .unwrap_err();

    assert!(matches!(
        error,
        taiyi_llm_catalog::CatalogCostEstimationError::Catalog(
            taiyi_llm_catalog::CatalogError::UnknownModelId { ref provider_id, ref model_id }
        ) if provider_id == "openai" && model_id == "missing"
    ));
}

#[test]
fn estimates_non_overlapping_cached_cache_write_and_reasoning_breakdown_costs() {
    let cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: 3_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        cached_input_token_price: Some(TokenPrice {
            amount_microunits: 300_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        cache_creation_input_token_price: Some(TokenPrice {
            amount_microunits: 3_750_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: 15_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        reasoning_token_price: Some(TokenPrice {
            amount_microunits: 20_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-12-31".to_string(),
        source: None,
    };
    // Total input = 1_000_000 = 200_000 regular + 600_000 cached + 200_000 cache_creation
    // Total output = 500_000 = 300_000 regular + 200_000 reasoning
    let usage = LlmUsage {
        input_tokens: Some(1_000_000),
        output_tokens: Some(500_000),
        total_tokens: Some(1_500_000),
        cached_input_tokens: Some(600_000),
        cache_creation_input_tokens: Some(200_000),
        reasoning_tokens: Some(200_000),
        ..Default::default()
    };

    let estimate = estimate_model_cost(&cost, Some(&usage)).unwrap();
    assert_eq!(estimate.input_cost_microunits, 600_000);
    assert_eq!(estimate.cached_input_cost_microunits, 180_000);
    assert_eq!(estimate.cache_creation_input_cost_microunits, 750_000);
    assert_eq!(estimate.output_cost_microunits, 4_500_000);
    assert_eq!(estimate.reasoning_cost_microunits, 4_000_000);
    assert_eq!(estimate.total_cost_microunits, 10_030_000);

    // Without optional breakdown prices, falls back cleanly to base input/output rates.
    let base_only = ModelCost {
        input_token_price: cost.input_token_price.clone(),
        output_token_price: cost.output_token_price.clone(),
        effective_date: "2026-12-31".to_string(),
        ..Default::default()
    };
    let fallback = estimate_model_cost(&base_only, Some(&usage)).unwrap();
    assert_eq!(fallback.input_cost_microunits, 3_000_000);
    assert_eq!(fallback.cached_input_cost_microunits, 0);
    assert_eq!(fallback.cache_creation_input_cost_microunits, 0);
    assert_eq!(fallback.output_cost_microunits, 7_500_000);
    assert_eq!(fallback.reasoning_cost_microunits, 0);
    assert_eq!(fallback.total_cost_microunits, 10_500_000);
}

#[test]
fn clamps_oversized_subset_tokens_and_rejects_mixed_breakdown_currency() {
    let cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: 1_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        cached_input_token_price: Some(TokenPrice {
            amount_microunits: 100_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        cache_creation_input_token_price: Some(TokenPrice {
            amount_microunits: 2_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: 4_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        reasoning_token_price: Some(TokenPrice {
            amount_microunits: 8_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-12-31".to_string(),
        source: None,
    };

    // Malformed usage where subset counts exceed total input/output must never underflow or overbill.
    let malformed = LlmUsage {
        input_tokens: Some(1_000_000),
        output_tokens: Some(500_000),
        cached_input_tokens: Some(900_000),
        cache_creation_input_tokens: Some(500_000),
        reasoning_tokens: Some(999_999),
        ..Default::default()
    };
    let clamped = estimate_model_cost(&cost, Some(&malformed)).unwrap();
    assert_eq!(clamped.cached_input_cost_microunits, 90_000);
    assert_eq!(clamped.cache_creation_input_cost_microunits, 200_000);
    assert_eq!(clamped.input_cost_microunits, 0);
    assert_eq!(clamped.reasoning_cost_microunits, 4_000_000);
    assert_eq!(clamped.output_cost_microunits, 0);
    assert_eq!(clamped.total_cost_microunits, 4_290_000);

    // Mixed currency in optional breakdown price is rejected.
    let mut mixed = cost;
    mixed.reasoning_token_price.as_mut().unwrap().currency = "EUR".to_string();
    assert_eq!(
        estimate_model_cost(&mixed, Some(&malformed)).unwrap_err(),
        CostEstimationError::MixedCurrency {
            input_currency: "USD".to_string(),
            output_currency: "EUR".to_string(),
        }
    );
}

#[test]
fn estimates_zero_price_partial_breakdown_and_overflow_saturation() {
    // 1. Zero-price local/free model including zero optional breakdown prices.
    let free_cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: 0,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        cached_input_token_price: Some(TokenPrice {
            amount_microunits: 0,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: 0,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-12-31".to_string(),
        ..Default::default()
    };
    let usage = LlmUsage {
        input_tokens: Some(1_000_000),
        output_tokens: Some(500_000),
        cached_input_tokens: Some(400_000),
        cache_creation_input_tokens: Some(200_000),
        reasoning_tokens: Some(100_000),
        ..Default::default()
    };
    let free_est = estimate_model_cost(&free_cost, Some(&usage)).unwrap();
    assert_eq!(free_est.total_cost_microunits, 0);
    assert_eq!(free_est.input_cost_microunits, 0);
    assert_eq!(free_est.cached_input_cost_microunits, 0);

    // 2. Partial optional breakdown: cached_input_token_price is Some while
    // cache_creation_input_token_price is None -> cache_creation stays in regular input rate.
    let partial_cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: 1_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        cached_input_token_price: Some(TokenPrice {
            amount_microunits: 100_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: 2_000_000,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-12-31".to_string(),
        ..Default::default()
    };
    let partial_est = estimate_model_cost(&partial_cost, Some(&usage)).unwrap();
    // 400k cached @ 100k/M = 40_000; remaining 600k (incl. 200k unpriced cache_creation) @ 1M/M = 600_000
    assert_eq!(partial_est.cached_input_cost_microunits, 40_000);
    assert_eq!(partial_est.cache_creation_input_cost_microunits, 0);
    assert_eq!(partial_est.input_cost_microunits, 600_000);
    assert_eq!(partial_est.output_cost_microunits, 1_000_000);
    assert_eq!(partial_est.total_cost_microunits, 1_640_000);

    // 3. Extreme values saturate to u64::MAX without panic or wrap.
    let huge_cost = ModelCost {
        input_token_price: Some(TokenPrice {
            amount_microunits: u64::MAX,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        output_token_price: Some(TokenPrice {
            amount_microunits: u64::MAX,
            currency: "USD".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-12-31".to_string(),
        ..Default::default()
    };
    let huge_usage = LlmUsage {
        input_tokens: Some(u32::MAX),
        output_tokens: Some(u32::MAX),
        ..Default::default()
    };
    let saturated = estimate_model_cost(&huge_cost, Some(&huge_usage)).unwrap();
    assert_eq!(saturated.input_cost_microunits, u64::MAX);
    assert_eq!(saturated.output_cost_microunits, u64::MAX);
    assert_eq!(saturated.total_cost_microunits, u64::MAX);
}

#[test]
fn catalog_cost_estimator_bridges_model_catalog_to_observe_advisory_summary() {
    use std::sync::Arc;
    use taiyi_llm_catalog::CatalogCostEstimator;
    use taiyi_llm_observe::AdvisoryCostEstimator;

    let catalog = Arc::new(
        parse_model_catalog_json(include_str!(
            "../../../examples/catalog/openai_compatible.json"
        ))
        .unwrap(),
    );
    let estimator = CatalogCostEstimator::new(catalog);
    let usage = LlmUsage {
        input_tokens: Some(1_000_000),
        output_tokens: Some(500_000),
        total_tokens: Some(1_500_000),
        ..Default::default()
    };

    let summary = estimator
        .estimate("openai", "gpt-4o-mini", &usage)
        .expect("priced catalog model produces advisory summary");
    assert_eq!(summary.currency, "USD");
    assert!(summary.total_cost_microunits > 0);
    assert!(summary.source_label.is_some());

    // Unknown models or missing token counts return None gracefully without failing execution.
    assert!(estimator.estimate("openai", "missing", &usage).is_none());
    assert!(estimator
        .estimate("openai", "gpt-4o-mini", &LlmUsage::default())
        .is_none());
}
