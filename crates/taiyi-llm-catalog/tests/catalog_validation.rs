use taiyi_llm_catalog::{
    validate_model_catalog, CatalogError, ModelCatalog, ModelCatalogEntry, ProviderCatalogEntry,
    ProviderKind,
};

fn provider(provider_id: &str, model_id: &str) -> ProviderCatalogEntry {
    ProviderCatalogEntry {
        provider_id: provider_id.to_string(),
        display_name: provider_id.to_string(),
        provider_kind: ProviderKind::Static,
        source: None,
        models: vec![ModelCatalogEntry {
            provider_id: provider_id.to_string(),
            model_id: model_id.to_string(),
            display_name: model_id.to_string(),
            context_window_tokens: Some(8192),
            max_output_tokens: Some(1024),
            input_modalities: Default::default(),
            output_modalities: Default::default(),
            capabilities: Default::default(),
            source: None,
            metadata: Default::default(),
        }],
        metadata: Default::default(),
    }
}

#[test]
fn rejects_duplicate_provider_ids() {
    let catalog = ModelCatalog {
        providers: vec![provider("static", "a"), provider("static", "b")],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(
        error,
        CatalogError::DuplicateProviderId { ref provider_id } if provider_id == "static"
    ));
}

#[test]
fn rejects_duplicate_model_ids_within_provider() {
    let mut entry = provider("static", "same-model");
    entry.models.push(entry.models[0].clone());
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(
        error,
        CatalogError::DuplicateModelId { ref provider_id, ref model_id }
            if provider_id == "static" && model_id == "same-model"
    ));
}

#[test]
fn rejects_empty_provider_id() {
    let catalog = ModelCatalog {
        providers: vec![provider("", "model")],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(error, CatalogError::MissingRequiredField { ref field } if *field == "provider_id"));
}

#[test]
fn rejects_model_provider_mismatch() {
    let mut entry = provider("static", "model");
    entry.models[0].provider_id = "other".to_string();
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(
        error,
        CatalogError::ModelProviderMismatch {
            ref provider_id,
            ref model_provider_id,
            ref model_id,
        } if provider_id == "static" && model_provider_id == "other" && model_id == "model"
    ));
}
