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
}
