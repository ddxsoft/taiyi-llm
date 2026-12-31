//! Runtime configuration contracts for the Taiyi shared LLM provider layer.

pub mod profile;
pub mod provider;
pub mod validation;

pub use profile::{
    LlmBackoffConfig, LlmCredentialCooldownConfig, LlmFallbackPolicyConfig, LlmProfileConfig,
    LlmProfileRouteConfig,
};
pub use provider::{
    LlmCapabilities, LlmProviderConfig, LlmProviderCredentialConfig, LlmProviderKind,
    LlmProviderRequestDefaults, LlmRuntimeConfig,
};
pub use validation::{validate_runtime_config, RuntimeConfigError};

#[cfg(feature = "yaml")]
#[deprecated(
    note = "use parse_runtime_config_yaml_checked; serde_yaml error exposure will be removed in v0.5.0"
)]
pub fn parse_runtime_config_yaml(input: &str) -> Result<LlmRuntimeConfig, serde_yaml::Error> {
    serde_yaml::from_str(input)
}

/// Parses and validates a YAML runtime configuration without exposing the
/// underlying YAML parser's error type in the public API.
#[cfg(feature = "yaml")]
pub fn parse_runtime_config_yaml_checked(
    input: &str,
) -> Result<LlmRuntimeConfig, RuntimeConfigError> {
    let config: LlmRuntimeConfig =
        serde_yaml::from_str(input).map_err(|err| RuntimeConfigError::ParseError {
            message: err.to_string(),
        })?;
    validate_runtime_config(&config)?;
    Ok(config)
}
