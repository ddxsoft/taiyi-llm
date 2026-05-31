use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmProfileConfig {
    pub id: String,
    pub routes: Vec<LlmProfileRouteConfig>,
    pub fallback_profile_ids: Vec<String>,
    pub fallback_policy: LlmFallbackPolicyConfig,
    pub required_capabilities: crate::provider::LlmCapabilities,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmProfileRouteConfig {
    pub route_id: String,
    pub provider_id: String,
    pub model: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LlmFallbackPolicyConfig {
    pub max_attempts_per_route: Option<usize>,
    pub base_backoff_ms: Option<u64>,
    pub max_backoff_ms: Option<u64>,
    pub suppress_ttl_ms: Option<u64>,
    pub fallback_on_invalid_request: Option<bool>,
    pub revert_after_ttl_ms: Option<u64>,
}
