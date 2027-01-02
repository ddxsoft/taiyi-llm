use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{CatalogSource, ModelCatalogEntry};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    OpenAiCompatible,
    #[serde(alias = "openai_responses")]
    OpenAiResponses,
    Anthropic,
    Gemini,
    Ollama,
    Static,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ProviderCatalogEntry {
    pub provider_id: String,
    pub display_name: String,
    pub provider_kind: ProviderKind,
    pub source: Option<CatalogSource>,
    #[serde(default)]
    pub models: Vec<ModelCatalogEntry>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelCatalog {
    #[serde(default)]
    pub providers: Vec<ProviderCatalogEntry>,
}

impl ModelCatalog {
    pub fn provider(
        &self,
        provider_id: &str,
    ) -> Result<&ProviderCatalogEntry, crate::CatalogError> {
        self.providers
            .iter()
            .find(|provider| provider.provider_id == provider_id)
            .ok_or_else(|| crate::CatalogError::UnknownProviderId {
                provider_id: provider_id.to_string(),
            })
    }

    pub fn model(
        &self,
        provider_id: &str,
        model_id: &str,
    ) -> Result<&crate::ModelCatalogEntry, crate::CatalogError> {
        let provider = self.provider(provider_id)?;
        provider
            .models
            .iter()
            .find(|model| model.model_id == model_id)
            .ok_or_else(|| crate::CatalogError::UnknownModelId {
                provider_id: provider_id.to_string(),
                model_id: model_id.to_string(),
            })
    }

    pub fn validate_model_capabilities(
        &self,
        provider_id: &str,
        model_id: &str,
        requirement: &crate::CapabilityRequirement,
    ) -> Result<crate::CapabilityValidation, crate::CatalogError> {
        let model = self.model(provider_id, model_id)?;
        Ok(crate::validate_model_capabilities(model, requirement))
    }

    pub fn estimate_model_cost(
        &self,
        provider_id: &str,
        model_id: &str,
        usage: Option<&taiyi_llm_core::LlmUsage>,
    ) -> Result<crate::CostEstimate, crate::CatalogCostEstimationError> {
        let model = self.model(provider_id, model_id)?;
        let cost = model
            .cost
            .as_ref()
            .ok_or(crate::CostEstimationError::MissingPriceMetadata { field: "cost" })?;
        Ok(crate::estimate_model_cost(cost, usage)?)
    }
}
