use taiyi_llm_catalog::{
    validate_model_catalog, CatalogError, ModelCatalog, ModelCatalogEntry, ModelCost,
    ProviderCatalogEntry, ProviderKind, TokenPrice, TokenPriceUnit,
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
            cost: None,
            source: None,
            metadata: Default::default(),
        }],
        metadata: Default::default(),
    }
}

fn usd_price(amount_microunits: u64) -> TokenPrice {
    TokenPrice {
        amount_microunits,
        currency: "USD".to_string(),
        unit: TokenPriceUnit::PerMillionTokens,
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

    assert!(
        matches!(error, CatalogError::MissingRequiredField { field } if field == "provider_id")
    );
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

#[test]
fn rejects_forbidden_provider_metadata_key() {
    let mut entry = provider("static", "model");
    entry
        .metadata
        .insert("credential".to_string(), "env".to_string());
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(
        error,
        CatalogError::ForbiddenMetadataKey { ref key } if key == "credential"
    ));
}

#[test]
fn rejects_forbidden_source_metadata_key() {
    let mut entry = provider("static", "model");
    entry.source = Some(taiyi_llm_catalog::CatalogSource {
        name: "fixture".to_string(),
        effective_date: Some("2026-06-02".to_string()),
        url: None,
        metadata: [("api_key".to_string(), "never".to_string())].into(),
    });
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(
        error,
        CatalogError::ForbiddenMetadataKey { ref key } if key == "api_key"
    ));
}

#[test]
fn rejects_empty_metadata_key() {
    let mut entry = provider("static", "model");
    entry.metadata.insert("".to_string(), "value".to_string());
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(error, CatalogError::InvalidMetadataKey { .. }));
}

#[test]
fn rejects_cost_with_missing_effective_date() {
    let mut entry = provider("static", "model");
    entry.models[0].cost = Some(ModelCost {
        input_token_price: Some(usd_price(100)),
        output_token_price: Some(usd_price(200)),
        effective_date: " ".to_string(),
        source: None,
        ..Default::default()
    });
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(
        error,
        CatalogError::MissingRequiredField { field } if field == "cost.effective_date"
    ));
}

#[test]
fn allows_zero_token_price_for_local_or_free_models() {
    let mut entry = provider("ollama", "llama3");
    entry.models[0].cost = Some(ModelCost {
        input_token_price: Some(usd_price(0)),
        output_token_price: Some(usd_price(0)),
        effective_date: "2026-06-02".to_string(),
        source: None,
        ..Default::default()
    });
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    assert!(validate_model_catalog(&catalog).is_ok());
}

#[test]
fn rejects_mixed_cost_currency() {
    let mut entry = provider("static", "model");
    entry.models[0].cost = Some(ModelCost {
        input_token_price: Some(usd_price(100)),
        output_token_price: Some(TokenPrice {
            amount_microunits: 200,
            currency: "CNY".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-06-02".to_string(),
        source: None,
        ..Default::default()
    });
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(error, CatalogError::MixedCostCurrency { .. }));
}

#[test]
fn rejects_mixed_currency_in_optional_breakdown_prices() {
    let mut entry = provider("static", "model");
    entry.models[0].cost = Some(ModelCost {
        input_token_price: Some(usd_price(100)),
        output_token_price: Some(usd_price(200)),
        cached_input_token_price: Some(TokenPrice {
            amount_microunits: 25,
            currency: "EUR".to_string(),
            unit: TokenPriceUnit::PerMillionTokens,
        }),
        effective_date: "2026-12-31".to_string(),
        ..Default::default()
    });
    let catalog = ModelCatalog {
        providers: vec![entry],
    };

    let error = validate_model_catalog(&catalog).unwrap_err();

    assert!(matches!(error, CatalogError::MixedCostCurrency { .. }));
}
