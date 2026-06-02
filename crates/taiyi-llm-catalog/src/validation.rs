use std::collections::BTreeSet;

use crate::{CatalogError, ModelCatalog};

pub fn validate_model_catalog(catalog: &ModelCatalog) -> Result<(), CatalogError> {
    let mut provider_ids = BTreeSet::new();

    for provider in &catalog.providers {
        validate_required("provider_id", &provider.provider_id)?;
        validate_required("display_name", &provider.display_name)?;

        if !provider_ids.insert(provider.provider_id.as_str()) {
            return Err(CatalogError::DuplicateProviderId {
                provider_id: provider.provider_id.clone(),
            });
        }

        let mut model_ids = BTreeSet::new();
        for model in &provider.models {
            validate_required("model_id", &model.model_id)?;
            validate_required("display_name", &model.display_name)?;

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
