use std::collections::{BTreeMap, BTreeSet};

use crate::{CatalogError, ModelCatalog};

const FORBIDDEN_METADATA_KEYS: &[&str] = &[
    "api_key",
    "secret",
    "credential",
    "credentials",
    "account",
    "billing_account",
    "bearer",
    "x-api-key",
    "trust",
    "readiness",
    "tui",
    "marketplace",
    "ranking",
];

pub fn validate_model_catalog(catalog: &ModelCatalog) -> Result<(), CatalogError> {
    let mut provider_ids = BTreeSet::new();

    for provider in &catalog.providers {
        validate_required("provider_id", &provider.provider_id)?;
        validate_required("display_name", &provider.display_name)?;
        validate_metadata(&provider.metadata)?;
        if let Some(source) = &provider.source {
            validate_metadata(&source.metadata)?;
        }

        if !provider_ids.insert(provider.provider_id.as_str()) {
            return Err(CatalogError::DuplicateProviderId {
                provider_id: provider.provider_id.clone(),
            });
        }

        let mut model_ids = BTreeSet::new();
        for model in &provider.models {
            validate_required("model_id", &model.model_id)?;
            validate_required("display_name", &model.display_name)?;
            validate_metadata(&model.metadata)?;
            if let Some(source) = &model.source {
                validate_metadata(&source.metadata)?;
            }

            if model.provider_id != provider.provider_id {
                return Err(CatalogError::ModelProviderMismatch {
                    provider_id: provider.provider_id.clone(),
                    model_provider_id: model.provider_id.clone(),
                    model_id: model.model_id.clone(),
                });
            }

            if !model_ids.insert(model.model_id.as_str()) {
                return Err(CatalogError::DuplicateModelId {
                    provider_id: provider.provider_id.clone(),
                    model_id: model.model_id.clone(),
                });
            }
        }
    }

    Ok(())
}

fn validate_required(field: &'static str, value: &str) -> Result<(), CatalogError> {
    if value.trim().is_empty() {
        return Err(CatalogError::MissingRequiredField { field });
    }
    Ok(())
}

fn validate_metadata(metadata: &BTreeMap<String, String>) -> Result<(), CatalogError> {
    for key in metadata.keys() {
        let normalized = key.trim().to_ascii_lowercase();
        if normalized.is_empty() || normalized != *key {
            return Err(CatalogError::InvalidMetadataKey { key: key.clone() });
        }
        if FORBIDDEN_METADATA_KEYS.contains(&normalized.as_str()) {
            return Err(CatalogError::ForbiddenMetadataKey { key: key.clone() });
        }
    }
    Ok(())
}
