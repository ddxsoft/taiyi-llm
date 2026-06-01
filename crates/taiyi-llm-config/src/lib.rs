//! Runtime configuration contracts for the Taiyi shared LLM provider layer.

pub mod profile;
pub mod provider;
pub mod validation;

pub use profile::{LlmFallbackPolicyConfig, LlmProfileConfig, LlmProfileRouteConfig};
pub use provider::{
    LlmCapabilities, LlmProviderConfig, LlmProviderCredentialConfig, LlmProviderKind,
    LlmProviderRequestDefaults, LlmRuntimeConfig,
};
pub use validation::{validate_runtime_config, RuntimeConfigError};

#[cfg(feature = "yaml")]
pub fn parse_runtime_config_yaml(input: &str) -> Result<LlmRuntimeConfig, serde_yaml::Error> {
    serde_yaml::from_str(input)
}
