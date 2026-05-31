use taiyi_llm_config::{
    validate_runtime_config, LlmCapabilities, LlmFallbackPolicyConfig, LlmProfileConfig,
    LlmProfileRouteConfig, LlmProviderConfig, LlmProviderCredentialConfig, LlmProviderKind,
    LlmRuntimeConfig, RuntimeConfigError,
};

fn provider(id: &str) -> LlmProviderConfig {
    LlmProviderConfig {
        id: id.to_string(),
        kind: LlmProviderKind::OpenAiCompatible,
        endpoint: Some("https://example.invalid/v1".to_string()),
        default_model: Some("gpt-test".to_string()),
        credential: LlmProviderCredentialConfig::Env {
            names: vec!["OPENAI_API_KEY".to_string()],
        },
        capabilities: LlmCapabilities {
            text: true,
            tool_calling: true,
            json_object: true,
            streaming: false,
            vision: false,
        },
    }
}

fn profile(id: &str, provider_id: &str) -> LlmProfileConfig {
    LlmProfileConfig {
        id: id.to_string(),
        routes: vec![LlmProfileRouteConfig {
            route_id: "primary".to_string(),
            provider_id: provider_id.to_string(),
            model: None,
        }],
        fallback_profile_ids: Vec::new(),
        fallback_policy: LlmFallbackPolicyConfig::default(),
        required_capabilities: LlmCapabilities::default(),
    }
}

#[test]
fn valid_runtime_config_passes() {
    let config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };

    validate_runtime_config(&config).unwrap();
}

#[test]
fn duplicate_provider_ids_fail() {
    let config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary"), provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::DuplicateProviderId { .. })
    ));
}

#[test]
fn route_referencing_missing_provider_fails() {
    let config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "missing")],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::UnknownProviderId { .. })
    ));
}

#[test]
fn empty_profile_routes_fail() {
    let mut config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };
    config.profiles[0].routes.clear();

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::EmptyFallbackChain { .. })
    ));
}
