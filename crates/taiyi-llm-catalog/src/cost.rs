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

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelCost {
    pub input_token_price: Option<TokenPrice>,
    pub output_token_price: Option<TokenPrice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_token_price: Option<TokenPrice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_token_price: Option<TokenPrice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_token_price: Option<TokenPrice>,
    pub effective_date: String,
    pub source: Option<CatalogSource>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CostEstimate {
    pub input_cost_microunits: u64,
    pub cached_input_cost_microunits: u64,
    pub cache_creation_input_cost_microunits: u64,
    pub output_cost_microunits: u64,
    pub reasoning_cost_microunits: u64,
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

    for other_price in [
        Some(output_price),
        cost.cached_input_token_price.as_ref(),
        cost.cache_creation_input_token_price.as_ref(),
        cost.reasoning_token_price.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        if input_price.currency != other_price.currency {
            return Err(CostEstimationError::MixedCurrency {
                input_currency: input_price.currency.clone(),
                output_currency: other_price.currency.clone(),
            });
        }
    }

    let mut remaining_input = input_tokens;
    let cached_input_cost_microunits =
        match (&cost.cached_input_token_price, usage.cached_input_tokens) {
            (Some(price), Some(tokens)) => {
                let billed = tokens.min(remaining_input);
                remaining_input = remaining_input.saturating_sub(billed);
                price_tokens(price, billed)
            }
            _ => 0,
        };
    let cache_creation_input_cost_microunits = match (
        &cost.cache_creation_input_token_price,
        usage.cache_creation_input_tokens,
    ) {
        (Some(price), Some(tokens)) => {
            let billed = tokens.min(remaining_input);
            remaining_input = remaining_input.saturating_sub(billed);
            price_tokens(price, billed)
        }
        _ => 0,
    };
    let input_cost_microunits = price_tokens(input_price, remaining_input);

    let mut remaining_output = output_tokens;
    let reasoning_cost_microunits = match (&cost.reasoning_token_price, usage.reasoning_tokens) {
        (Some(price), Some(tokens)) => {
            let billed = tokens.min(remaining_output);
            remaining_output = remaining_output.saturating_sub(billed);
            price_tokens(price, billed)
        }
        _ => 0,
    };
    let output_cost_microunits = price_tokens(output_price, remaining_output);

    let total_cost_microunits = input_cost_microunits
        .saturating_add(cached_input_cost_microunits)
        .saturating_add(cache_creation_input_cost_microunits)
        .saturating_add(output_cost_microunits)
        .saturating_add(reasoning_cost_microunits);

    Ok(CostEstimate {
        input_cost_microunits,
        cached_input_cost_microunits,
        cache_creation_input_cost_microunits,
        output_cost_microunits,
        reasoning_cost_microunits,
        total_cost_microunits,
        currency: input_price.currency.clone(),
        effective_date: cost.effective_date.clone(),
        source: cost.source.clone(),
    })
}

impl CostEstimate {
    /// Projects this catalog cost estimate into a provider-neutral [`taiyi_llm_observe::AdvisoryCostSummary`].
    pub fn to_advisory_summary(&self) -> taiyi_llm_observe::AdvisoryCostSummary {
        taiyi_llm_observe::AdvisoryCostSummary {
            input_cost_microunits: self.input_cost_microunits,
            cached_input_cost_microunits: self.cached_input_cost_microunits,
            cache_creation_input_cost_microunits: self.cache_creation_input_cost_microunits,
            output_cost_microunits: self.output_cost_microunits,
            reasoning_cost_microunits: self.reasoning_cost_microunits,
            total_cost_microunits: self.total_cost_microunits,
            currency: self.currency.clone(),
            effective_date: self.effective_date.clone(),
            source_label: self.source.as_ref().map(|source| source.name.clone()),
        }
    }
}

/// Bridges a static [`crate::ModelCatalog`] to [`taiyi_llm_observe::AdvisoryCostEstimator`]
/// so `ReliableLlmDriver` can attach advisory cost summaries without coupling to catalog IO.
#[derive(Clone, Debug)]
pub struct CatalogCostEstimator {
    catalog: std::sync::Arc<crate::ModelCatalog>,
}

impl CatalogCostEstimator {
    pub fn new(catalog: std::sync::Arc<crate::ModelCatalog>) -> Self {
        Self { catalog }
    }
}

impl taiyi_llm_observe::AdvisoryCostEstimator for CatalogCostEstimator {
    fn estimate(
        &self,
        provider_id: &str,
        model: &str,
        usage: &taiyi_llm_core::LlmUsage,
    ) -> Option<taiyi_llm_observe::AdvisoryCostSummary> {
        self.catalog
            .estimate_model_cost(provider_id, model, Some(usage))
            .ok()
            .map(|estimate| estimate.to_advisory_summary())
    }
}

fn price_tokens(price: &TokenPrice, tokens: u32) -> u64 {
    match price.unit {
        TokenPriceUnit::PerMillionTokens => {
            let microunits = u128::from(price.amount_microunits) * u128::from(tokens) / 1_000_000;
            u64::try_from(microunits).unwrap_or(u64::MAX)
        }
    }
}
