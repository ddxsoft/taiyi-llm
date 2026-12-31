use std::collections::{BTreeMap, BTreeSet};

use crate::{LlmCapabilities, LlmProviderConfig, LlmProviderCredentialConfig, LlmRuntimeConfig};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RuntimeConfigError {
    #[error("duplicate provider id: {provider_id}")]
    DuplicateProviderId { provider_id: String },
    #[error("duplicate profile id: {profile_id}")]
    DuplicateProfileId { profile_id: String },
    #[error("profile {profile_id} has no executable fallback attempts (empty routes or zero max_attempts_per_route)")]
    EmptyFallbackChain { profile_id: String },
    #[error("profile {profile_id} has duplicate route id: {route_id}")]
    DuplicateRouteId {
        profile_id: String,
        route_id: String,
    },
    #[error("profile {profile_id} route {route_id} references unknown provider {provider_id}")]
    UnknownProviderId {
        profile_id: String,
        route_id: String,
        provider_id: String,
    },
    #[error("profile {profile_id} references unknown fallback profile {fallback_profile_id}")]
    UnknownFallbackProfileId {
        profile_id: String,
        fallback_profile_id: String,
    },
    #[error("profile fallback graph contains a cycle involving {profile_id}")]
    FallbackProfileCycle { profile_id: String },
    #[error("profile {profile_id} route {route_id} has no model and provider {provider_id} has no default model")]
    MissingModel {
        profile_id: String,
        route_id: String,
        provider_id: String,
    },
    #[error("profile {profile_id} requires capability {capability} not supported by provider {provider_id}")]
    UnsupportedCapability {
        profile_id: String,
        provider_id: String,
        capability: &'static str,
    },
    #[error("provider {provider_id} credential env list is empty")]
    EmptyCredentialRefs { provider_id: String },
    #[error("provider {provider_id} has invalid default {field}")]
    InvalidProviderDefault {
        provider_id: String,
        field: &'static str,
    },
    #[error("provider {provider_id} default {field} requires capability {capability}")]
    UnsupportedProviderDefault {
        provider_id: String,
        field: &'static str,
        capability: &'static str,
    },
    #[error("profile {profile_id} has invalid fallback policy field {field}")]
    InvalidFallbackPolicy {
        profile_id: String,
        field: &'static str,
    },
    #[error("failed to parse runtime config: {message}")]
    ParseError { message: String },
}

pub fn validate_runtime_config(config: &LlmRuntimeConfig) -> Result<(), RuntimeConfigError> {
    let providers = validate_providers(config)?;
    validate_profiles(config, &providers)?;
    Ok(())
}

fn validate_providers(
    config: &LlmRuntimeConfig,
) -> Result<BTreeMap<&str, &LlmProviderConfig>, RuntimeConfigError> {
    let mut providers = BTreeMap::new();
    for provider in &config.providers {
        if providers.insert(provider.id.as_str(), provider).is_some() {
            return Err(RuntimeConfigError::DuplicateProviderId {
                provider_id: provider.id.clone(),
            });
        }

        if let LlmProviderCredentialConfig::Env { names } = &provider.credential {
            if names.is_empty() {
                return Err(RuntimeConfigError::EmptyCredentialRefs {
                    provider_id: provider.id.clone(),
                });
            }
        }

        if provider.defaults.timeout_ms == Some(0) {
            return Err(RuntimeConfigError::InvalidProviderDefault {
                provider_id: provider.id.clone(),
                field: "timeout_ms",
            });
        }

        if provider.defaults.stream_timeout_ms == Some(0) {
            return Err(RuntimeConfigError::InvalidProviderDefault {
                provider_id: provider.id.clone(),
                field: "stream_timeout_ms",
            });
        }

        if provider.defaults.connect_timeout_ms == Some(0) {
            return Err(RuntimeConfigError::InvalidProviderDefault {
                provider_id: provider.id.clone(),
                field: "connect_timeout_ms",
            });
        }

        if provider.defaults.stream_idle_timeout_ms == Some(0) {
            return Err(RuntimeConfigError::InvalidProviderDefault {
                provider_id: provider.id.clone(),
                field: "stream_idle_timeout_ms",
            });
        }

        if provider.defaults.stream_idle_timeout_ms.is_some() && !provider.capabilities.streaming {
            return Err(RuntimeConfigError::UnsupportedProviderDefault {
                provider_id: provider.id.clone(),
                field: "stream_idle_timeout_ms",
                capability: "streaming",
            });
        }

        if provider.defaults.max_retries == Some(0) {
            return Err(RuntimeConfigError::InvalidProviderDefault {
                provider_id: provider.id.clone(),
                field: "max_retries",
            });
        }

        if provider.defaults.response_format_json_object == Some(true)
            && !provider.capabilities.json_object
        {
            return Err(RuntimeConfigError::UnsupportedProviderDefault {
                provider_id: provider.id.clone(),
                field: "response_format_json_object",
                capability: "json_object",
            });
        }

        if provider.defaults.stream_timeout_ms.is_some() && !provider.capabilities.streaming {
            return Err(RuntimeConfigError::UnsupportedProviderDefault {
                provider_id: provider.id.clone(),
                field: "stream_timeout_ms",
                capability: "streaming",
            });
        }

        if !valid_provider_option_allowlist(&provider.defaults.provider_option_allowlist) {
            return Err(RuntimeConfigError::InvalidProviderDefault {
                provider_id: provider.id.clone(),
                field: "provider_option_allowlist",
            });
        }
    }
    Ok(providers)
}

fn valid_provider_option_allowlist(keys: &[String]) -> bool {
    keys.iter().all(|key| {
        let trimmed = key.trim();
        !trimmed.is_empty()
            && trimmed == key
            && trimmed
                .chars()
                .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' || ch == '-')
            && !matches!(
                trimmed,
                "catalog"
                    | "model_catalog"
                    | "cost"
                    | "cost_metadata"
                    | "marketplace"
                    | "ranking"
                    | "provider_rank"
                    | "tui"
                    | "trust"
                    | "readiness"
            )
    })
}

fn validate_profiles(
    config: &LlmRuntimeConfig,
    providers: &BTreeMap<&str, &LlmProviderConfig>,
) -> Result<(), RuntimeConfigError> {
    let mut profile_ids = BTreeSet::new();
    for profile in &config.profiles {
        if !profile_ids.insert(profile.id.as_str()) {
            return Err(RuntimeConfigError::DuplicateProfileId {
                profile_id: profile.id.clone(),
            });
        }
    }

    for profile in &config.profiles {
        // Preserve the public error enum: zero attempts makes the chain
        // unexecutable just as an empty route list does.
        if profile.routes.is_empty() || profile.fallback_policy.max_attempts_per_route == Some(0) {
            return Err(RuntimeConfigError::EmptyFallbackChain {
                profile_id: profile.id.clone(),
            });
        }

        validate_fallback_policy(&profile.id, &profile.fallback_policy)?;

        let mut route_ids = BTreeSet::new();
        for route in &profile.routes {
            if !route_ids.insert(route.route_id.as_str()) {
                return Err(RuntimeConfigError::DuplicateRouteId {
                    profile_id: profile.id.clone(),
                    route_id: route.route_id.clone(),
                });
            }

            let provider = providers.get(route.provider_id.as_str()).ok_or_else(|| {
                RuntimeConfigError::UnknownProviderId {
                    profile_id: profile.id.clone(),
                    route_id: route.route_id.clone(),
                    provider_id: route.provider_id.clone(),
                }
            })?;

            if route.model.is_none() && provider.default_model.is_none() {
                return Err(RuntimeConfigError::MissingModel {
                    profile_id: profile.id.clone(),
                    route_id: route.route_id.clone(),
                    provider_id: provider.id.clone(),
                });
            }

            validate_capabilities(
                &profile.id,
                &provider.id,
                &profile.required_capabilities,
                &provider.capabilities,
            )?;
        }

        for fallback_profile_id in &profile.fallback_profile_ids {
            if !profile_ids.contains(fallback_profile_id.as_str()) {
                return Err(RuntimeConfigError::UnknownFallbackProfileId {
                    profile_id: profile.id.clone(),
                    fallback_profile_id: fallback_profile_id.clone(),
                });
            }
        }
    }

    validate_fallback_profile_graph(config)?;

    Ok(())
}

fn validate_fallback_policy(
    profile_id: &str,
    policy: &crate::LlmFallbackPolicyConfig,
) -> Result<(), RuntimeConfigError> {
    let valid_u32_ms = 1..=u64::from(u32::MAX);
    if let Some(total_timeout_ms) = policy.total_timeout_ms {
        if !valid_u32_ms.contains(&total_timeout_ms) {
            return Err(RuntimeConfigError::InvalidFallbackPolicy {
                profile_id: profile_id.to_string(),
                field: "total_timeout_ms",
            });
        }
    }
    if let Some(limit) = policy.max_concurrent_requests {
        if !(1..=taiyi_llm_reliable::MAX_CONCURRENT_REQUESTS).contains(&limit) {
            return Err(RuntimeConfigError::InvalidFallbackPolicy {
                profile_id: profile_id.to_string(),
                field: "max_concurrent_requests",
            });
        }
    }
    if let Some(cooldown) = &policy.credential_cooldown {
        if let Some(ms) = cooldown.rate_limit_cooldown_ms {
            if !valid_u32_ms.contains(&ms) {
                return Err(RuntimeConfigError::InvalidFallbackPolicy {
                    profile_id: profile_id.to_string(),
                    field: "credential_cooldown.rate_limit_cooldown_ms",
                });
            }
        }
        if let Some(ms) = cooldown.auth_rejected_cooldown_ms {
            if !valid_u32_ms.contains(&ms) {
                return Err(RuntimeConfigError::InvalidFallbackPolicy {
                    profile_id: profile_id.to_string(),
                    field: "credential_cooldown.auth_rejected_cooldown_ms",
                });
            }
        }
    }
    if let Some(crate::LlmBackoffConfig::ExponentialWithJitter {
        base_ms,
        max_ms,
        jitter_ratio_bps,
    }) = &policy.backoff
    {
        if !valid_u32_ms.contains(base_ms)
            || !valid_u32_ms.contains(max_ms)
            || *max_ms < *base_ms
            || *jitter_ratio_bps > 10_000
        {
            return Err(RuntimeConfigError::InvalidFallbackPolicy {
                profile_id: profile_id.to_string(),
                field: "backoff",
            });
        }
    }
    Ok(())
}

fn validate_fallback_profile_graph(config: &LlmRuntimeConfig) -> Result<(), RuntimeConfigError> {
    let edges = config
        .profiles
        .iter()
        .map(|profile| {
            (
                profile.id.as_str(),
                profile
                    .fallback_profile_ids
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<BTreeMap<_, _>>();

    let mut visiting = BTreeSet::new();
    let mut visited = BTreeSet::new();

    for profile in &config.profiles {
        visit_profile(profile.id.as_str(), &edges, &mut visiting, &mut visited)?;
    }

    Ok(())
}

fn visit_profile<'a>(
    profile_id: &'a str,
    edges: &BTreeMap<&'a str, Vec<&'a str>>,
    visiting: &mut BTreeSet<&'a str>,
    visited: &mut BTreeSet<&'a str>,
) -> Result<(), RuntimeConfigError> {
    if visited.contains(profile_id) {
        return Ok(());
    }

    if !visiting.insert(profile_id) {
        return Err(RuntimeConfigError::FallbackProfileCycle {
            profile_id: profile_id.to_string(),
        });
    }

    if let Some(fallbacks) = edges.get(profile_id) {
        for fallback in fallbacks {
            visit_profile(fallback, edges, visiting, visited)?;
        }
    }

    visiting.remove(profile_id);
    visited.insert(profile_id);
    Ok(())
}

fn validate_capabilities(
    profile_id: &str,
    provider_id: &str,
    required: &LlmCapabilities,
    supported: &LlmCapabilities,
) -> Result<(), RuntimeConfigError> {
    let checks = [
        ("text", required.text, supported.text),
        (
            "tool_calling",
            required.tool_calling,
            supported.tool_calling,
        ),
        ("json_object", required.json_object, supported.json_object),
        ("streaming", required.streaming, supported.streaming),
        ("vision", required.vision, supported.vision),
    ];

    for (capability, needs, has) in checks {
        if needs && !has {
            return Err(RuntimeConfigError::UnsupportedCapability {
                profile_id: profile_id.to_string(),
                provider_id: provider_id.to_string(),
                capability,
            });
        }
    }

    Ok(())
}
