use serde::{Deserialize, Serialize};
use taiyi_llm_reliable::{FallbackRevertPolicy, LlmFallbackPolicy, LlmRoute};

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

impl LlmProfileRouteConfig {
    pub fn to_route(&self, default_model: &str) -> Result<LlmRoute, crate::RuntimeConfigError> {
        Ok(LlmRoute::new(
            self.route_id.clone(),
            self.provider_id.clone(),
            self.model
                .clone()
                .unwrap_or_else(|| default_model.to_string()),
        ))
    }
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

impl LlmFallbackPolicyConfig {
    pub fn into_policy(self) -> LlmFallbackPolicy {
        let default = LlmFallbackPolicy::default();
        LlmFallbackPolicy {
            max_attempts_per_route: self
                .max_attempts_per_route
                .unwrap_or(default.max_attempts_per_route),
            base_backoff_ms: self.base_backoff_ms.unwrap_or(default.base_backoff_ms),
            max_backoff_ms: self.max_backoff_ms.unwrap_or(default.max_backoff_ms),
            suppress_ttl_ms: self.suppress_ttl_ms.unwrap_or(default.suppress_ttl_ms),
            fallback_on_invalid_request: self
                .fallback_on_invalid_request
                .unwrap_or(default.fallback_on_invalid_request),
            revert_policy: self
                .revert_after_ttl_ms
                .map(FallbackRevertPolicy::AfterTtlMs)
                .unwrap_or(default.revert_policy),
        }
    }
}
