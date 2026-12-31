use serde::{Deserialize, Serialize};

use crate::CatalogSource;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenPriceUnit {
    PerMillionTokens,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct TokenPrice {
    pub amount_microunits: u64,
    pub currency: String,
    pub unit: TokenPriceUnit,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelCost {
    pub input_token_price: Option<TokenPrice>,
    pub output_token_price: Option<TokenPrice>,
    pub effective_date: String,
    pub source: Option<CatalogSource>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CostEstimate {
    pub input_cost_microunits: u64,
    pub output_cost_microunits: u64,
    pub total_cost_microunits: u64,
    pub currency: String,
    pub effective_date: String,
    pub source: Option<CatalogSource>,
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CostEstimationError {
    #[error("missing usage for cost estimation")]
    MissingUsage,
    #[error("missing usage token field: {field}")]
    MissingUsageTokens { field: &'static str },
    #[error("missing model price metadata: {field}")]
    MissingPriceMetadata { field: &'static str },
    #[error("mixed cost currency: {input_currency} vs {output_currency}")]
    MixedCurrency {
        input_currency: String,
        output_currency: String,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum CatalogCostEstimationError {
    #[error(transparent)]
    Catalog(#[from] crate::CatalogError),
    #[error(transparent)]
    Cost(#[from] CostEstimationError),
}

pub fn estimate_model_cost(
    cost: &ModelCost,
    usage: Option<&taiyi_llm_core::LlmUsage>,
) -> Result<CostEstimate, CostEstimationError> {
    let usage = usage.ok_or(CostEstimationError::MissingUsage)?;
    let input_tokens = usage
        .input_tokens
        .ok_or(CostEstimationError::MissingUsageTokens {
            field: "input_tokens",
        })?;
    let output_tokens = usage
        .output_tokens
        .ok_or(CostEstimationError::MissingUsageTokens {
            field: "output_tokens",
        })?;
    let input_price =
        cost.input_token_price
            .as_ref()
            .ok_or(CostEstimationError::MissingPriceMetadata {
                field: "input_token_price",
            })?;
    let output_price =
        cost.output_token_price
            .as_ref()
            .ok_or(CostEstimationError::MissingPriceMetadata {
                field: "output_token_price",
            })?;

    if input_price.currency != output_price.currency {
        return Err(CostEstimationError::MixedCurrency {
            input_currency: input_price.currency.clone(),
            output_currency: output_price.currency.clone(),
        });
    }

    let input_cost_microunits = price_tokens(input_price, input_tokens);
    let output_cost_microunits = price_tokens(output_price, output_tokens);

    Ok(CostEstimate {
        input_cost_microunits,
        output_cost_microunits,
        total_cost_microunits: input_cost_microunits.saturating_add(output_cost_microunits),
        currency: input_price.currency.clone(),
        effective_date: cost.effective_date.clone(),
        source: cost.source.clone(),
    })
}

fn price_tokens(price: &TokenPrice, tokens: u32) -> u64 {
    match price.unit {
        TokenPriceUnit::PerMillionTokens => {
            let microunits = u128::from(price.amount_microunits) * u128::from(tokens) / 1_000_000;
            u64::try_from(microunits).unwrap_or(u64::MAX)
        }
    }
}
