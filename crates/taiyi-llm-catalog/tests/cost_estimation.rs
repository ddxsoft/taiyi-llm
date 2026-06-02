use taiyi_llm_catalog::{
    CostEstimate, CostEstimationError, ModelCost, TokenPrice, TokenPriceUnit,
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
