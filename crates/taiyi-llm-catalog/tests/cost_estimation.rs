use taiyi_llm_core::LlmUsage;
use taiyi_llm_catalog::{
    estimate_model_cost, parse_model_catalog_json, CostEstimate, CostEstimationError, ModelCost,
    TokenPrice, TokenPriceUnit,
};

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
    };

    let estimate = CostEstimate {
        input_cost_microunits: 0,
        output_cost_microunits: 0,
        total_cost_microunits: 0,
        currency: "USD".to_string(),
        effective_date: cost.effective_date.clone(),
        source: cost.source.clone(),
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
    };
    let usage = LlmUsage {
        input_tokens: Some(1_000_000),
        output_tokens: Some(500_000),
        total_tokens: Some(1_500_000),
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
    };
    let usage = LlmUsage {
        input_tokens: None,
        output_tokens: Some(10),
        total_tokens: None,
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
