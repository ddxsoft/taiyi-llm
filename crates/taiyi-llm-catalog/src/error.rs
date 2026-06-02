#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("failed to parse catalog json")]
    Json(#[from] serde_json::Error),
    #[error("failed to read catalog file {path}")]
    ReadFile {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("duplicate provider id: {provider_id}")]
    DuplicateProviderId { provider_id: String },
    #[error("duplicate model id for provider {provider_id}: {model_id}")]
    DuplicateModelId {
        provider_id: String,
        model_id: String,
    },
    #[error("missing required catalog field: {field}")]
    MissingRequiredField { field: &'static str },
    #[error("provider {provider_id} has model {model_id} with mismatched provider id {model_provider_id}")]
    ModelProviderMismatch {
        provider_id: String,
        model_provider_id: String,
        model_id: String,
    },
    #[error("forbidden catalog metadata key: {key}")]
    ForbiddenMetadataKey { key: String },
    #[error("invalid catalog metadata key: {key}")]
    InvalidMetadataKey { key: String },
    #[error("invalid cost metadata field: {field}")]
    InvalidCostMetadata { field: &'static str },
    #[error("mixed cost currency for provider {provider_id} model {model_id}: {input_currency} vs {output_currency}")]
    MixedCostCurrency {
        provider_id: String,
        model_id: String,
        input_currency: String,
        output_currency: String,
    },
    #[error("unknown provider id: {provider_id}")]
    UnknownProviderId { provider_id: String },
    #[error("unknown model id for provider {provider_id}: {model_id}")]
    UnknownModelId {
        provider_id: String,
        model_id: String,
    },
}
