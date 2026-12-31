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

/// Parses and validates a YAML runtime configuration without exposing the
/// underlying YAML parser's error type or raw input values in the public API.
#[cfg(feature = "yaml")]
pub fn parse_runtime_config_yaml_checked(
    input: &str,
) -> Result<LlmRuntimeConfig, RuntimeConfigError> {
    let config: LlmRuntimeConfig = serde_yaml_ng::from_str(input).map_err(|err| {
        let message = match err.location() {
            Some(loc) => format!(
                "invalid YAML runtime config at line {} column {}",
                loc.line(),
                loc.column()
            ),
            None => "invalid YAML runtime config".to_string(),
        };
        RuntimeConfigError::ParseError { message }
    })?;
    validate_runtime_config(&config)?;
    Ok(config)
}
