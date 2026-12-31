use serde::{Deserialize, Serialize};
use taiyi_llm_reliable::{
    BackoffStrategy, CredentialCooldownPolicy, FallbackRevertPolicy, LlmFallbackPolicy, LlmRoute,
};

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
pub struct LlmCredentialCooldownConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_limit_cooldown_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_rejected_cooldown_ms: Option<u64>,
}

impl LlmCredentialCooldownConfig {
    pub fn into_policy(self) -> CredentialCooldownPolicy {
        let default = CredentialCooldownPolicy::default();
        CredentialCooldownPolicy {
            rate_limit_cooldown_ms: self
                .rate_limit_cooldown_ms
                .unwrap_or(default.rate_limit_cooldown_ms),
            auth_rejected_cooldown_ms: self
                .auth_rejected_cooldown_ms
                .unwrap_or(default.auth_rejected_cooldown_ms),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum LlmBackoffConfig {
    Linear,
    ExponentialWithJitter {
        base_ms: u64,
        max_ms: u64,
        #[serde(default)]
        jitter_ratio_bps: u16,
    },
}

impl LlmBackoffConfig {
    pub fn into_strategy(self) -> BackoffStrategy {
        match self {
            Self::Linear => BackoffStrategy::Linear,
            Self::ExponentialWithJitter {
                base_ms,
                max_ms,
                jitter_ratio_bps,
            } => BackoffStrategy::ExponentialWithJitter {
                base_ms,
                max_ms,
                jitter_ratio_bps,
            },
        }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_concurrent_requests: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credential_cooldown: Option<LlmCredentialCooldownConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backoff: Option<LlmBackoffConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_open_probe: Option<bool>,
}

impl LlmFallbackPolicyConfig {
    pub fn into_policy(self) -> LlmFallbackPolicy {
        self.to_policy()
    }

    pub fn to_policy(&self) -> LlmFallbackPolicy {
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

    pub fn to_backoff_strategy(&self) -> BackoffStrategy {
        self.backoff
            .clone()
            .map(LlmBackoffConfig::into_strategy)
            .unwrap_or_default()
    }

    pub fn to_credential_cooldown_policy(&self) -> Option<CredentialCooldownPolicy> {
        self.credential_cooldown
            .clone()
            .map(LlmCredentialCooldownConfig::into_policy)
    }
}
