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
        defaults: Default::default(),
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
fn invalid_provider_request_defaults_fail_validation() {
    let mut config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };
    config.providers[0].defaults.timeout_ms = Some(0);

    assert_eq!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::InvalidProviderDefault {
            provider_id: "openai-primary".to_string(),
            field: "timeout_ms",
        })
    );
}

#[test]
fn stream_timeout_default_must_be_positive() {
    let mut config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };
    config.providers[0].defaults.stream_timeout_ms = Some(0);

    assert_eq!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::InvalidProviderDefault {
            provider_id: "openai-primary".to_string(),
            field: "stream_timeout_ms",
        })
    );
}

#[test]
fn stream_timeout_requires_streaming_capability() {
    let mut config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };
    config.providers[0].capabilities.streaming = false;
    config.providers[0].defaults.stream_timeout_ms = Some(30_000);

    assert_eq!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::UnsupportedProviderDefault {
            provider_id: "openai-primary".to_string(),
            field: "stream_timeout_ms",
            capability: "streaming",
        })
    );
}

#[test]
fn provider_request_option_allowlist_rejects_empty_key() {
    let mut config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };
    config.providers[0]
        .defaults
        .provider_option_allowlist
        .push("".to_string());

    assert_eq!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::InvalidProviderDefault {
            provider_id: "openai-primary".to_string(),
            field: "provider_option_allowlist",
        })
    );
}

#[test]
fn provider_request_option_allowlist_rejects_reserved_scope_creep_keys() {
    let mut config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };
    config.providers[0]
        .defaults
        .provider_option_allowlist
        .push("cost_metadata".to_string());

    assert_eq!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::InvalidProviderDefault {
            provider_id: "openai-primary".to_string(),
            field: "provider_option_allowlist",
        })
    );
}

#[test]
fn json_object_default_requires_json_capability() {
    let mut config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile("default", "openai-primary")],
    };
    config.providers[0].capabilities.json_object = false;
    config.providers[0].defaults.response_format_json_object = Some(true);

    assert_eq!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::UnsupportedProviderDefault {
            provider_id: "openai-primary".to_string(),
            field: "response_format_json_object",
            capability: "json_object",
        })
    );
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

#[test]
fn duplicate_profile_ids_fail() {
    let config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![
            profile("default", "openai-primary"),
            profile("default", "openai-primary"),
        ],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::DuplicateProfileId { .. })
    ));
}

#[test]
fn duplicate_route_ids_inside_profile_fail() {
    let mut profile = profile("default", "openai-primary");
    profile.routes.push(LlmProfileRouteConfig {
        route_id: "primary".to_string(),
        provider_id: "openai-primary".to_string(),
        model: Some("gpt-test".to_string()),
    });
    let config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::DuplicateRouteId { .. })
    ));
}

#[test]
fn unknown_fallback_profile_reference_fails() {
    let mut profile = profile("default", "openai-primary");
    profile
        .fallback_profile_ids
        .push("missing-profile".to_string());
    let config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![profile],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::UnknownFallbackProfileId { .. })
    ));
}

#[test]
fn cyclic_profile_fallback_references_fail() {
    let mut default_profile = profile("default", "openai-primary");
    default_profile
        .fallback_profile_ids
        .push("backup".to_string());
    let mut backup_profile = profile("backup", "openai-primary");
    backup_profile
        .fallback_profile_ids
        .push("default".to_string());
    let config = LlmRuntimeConfig {
        providers: vec![provider("openai-primary")],
        profiles: vec![default_profile, backup_profile],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::FallbackProfileCycle { .. })
    ));
}

#[test]
fn missing_route_model_and_provider_default_model_fails() {
    let mut provider = provider("openai-primary");
    provider.default_model = None;
    let config = LlmRuntimeConfig {
        providers: vec![provider],
        profiles: vec![profile("default", "openai-primary")],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::MissingModel { .. })
    ));
}

#[test]
fn empty_env_credential_names_fail() {
    let mut provider = provider("openai-primary");
    provider.credential = LlmProviderCredentialConfig::Env { names: Vec::new() };
    let config = LlmRuntimeConfig {
        providers: vec![provider],
        profiles: vec![profile("default", "openai-primary")],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::EmptyCredentialRefs { .. })
    ));
}

#[test]
fn required_tool_calling_capability_must_be_supported() {
    let mut provider = provider("openai-primary");
    provider.capabilities.tool_calling = false;
    let mut profile = profile("default", "openai-primary");
    profile.required_capabilities.tool_calling = true;
    let config = LlmRuntimeConfig {
        providers: vec![provider],
        profiles: vec![profile],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::UnsupportedCapability {
            capability: "tool_calling",
            ..
        })
    ));
}

#[test]
fn required_json_object_capability_must_be_supported() {
    let mut provider = provider("openai-primary");
    provider.capabilities.json_object = false;
    let mut profile = profile("default", "openai-primary");
    profile.required_capabilities.json_object = true;
    let config = LlmRuntimeConfig {
        providers: vec![provider],
        profiles: vec![profile],
    };

    assert!(matches!(
        validate_runtime_config(&config),
        Err(RuntimeConfigError::UnsupportedCapability {
            capability: "json_object",
            ..
        })
    ));
}
