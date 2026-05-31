//! Runtime configuration contracts for the Taiyi shared LLM provider layer.

pub mod profile;
pub mod provider;
pub mod validation;

pub use profile::{LlmFallbackPolicyConfig, LlmProfileConfig, LlmProfileRouteConfig};
pub use provider::{
    LlmCapabilities, LlmProviderConfig, LlmProviderCredentialConfig, LlmProviderKind,
    LlmRuntimeConfig,
};
pub use validation::{validate_runtime_config, RuntimeConfigError};
