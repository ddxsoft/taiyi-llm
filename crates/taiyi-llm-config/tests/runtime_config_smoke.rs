use taiyi_llm_config::{
    validate_runtime_config, LlmCapabilities, LlmFallbackPolicyConfig, LlmProfileConfig,
    LlmProfileRouteConfig, LlmProviderConfig, LlmProviderCredentialConfig, LlmProviderKind,
    LlmProviderRequestDefaults, LlmRuntimeConfig, RuntimeConfigError,
};
use taiyi_llm_reliable::{CredentialPool, CredentialRef, FallbackRevertPolicy, LlmFallbackPolicy};

#[test]
fn zero_attempt_profile_is_not_executable() {
    let mut profile = profile_config("main", "p");
    profile.fallback_policy.max_attempts_per_route = Some(0);
    let mut config = LlmRuntimeConfig {
        providers: vec![provider_config("p")],
        profiles: vec![profile],
    };
    assert!(validate_runtime_config(&config).is_err());
    config.profiles[0].fallback_policy.max_attempts_per_route = Some(1);
    validate_runtime_config(&config).unwrap();
}

fn provider_config(id: &str) -> LlmProviderConfig {
    LlmProviderConfig {
        id: id.to_string(),
        kind: LlmProviderKind::OpenAiCompatible,
        endpoint: Some("https://api.openai.example/v1".to_string()),
        default_model: Some("gpt-4o-mini".to_string()),
        credential: LlmProviderCredentialConfig::Env {
            names: vec!["OPENAI_API_KEY".to_string()],
        },
        capabilities: LlmCapabilities {
            text: true,
            tool_calling: true,
            json_object: true,
            streaming: true,
            vision: false,
        },
        defaults: LlmProviderRequestDefaults::default(),
    }
}

fn profile_config(id: &str, provider_id: &str) -> LlmProfileConfig {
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
fn provider_config_expresses_v0_1_provider_kinds() {
    let kinds = [
        LlmProviderKind::OpenAiCompatible,
        LlmProviderKind::Anthropic,
        LlmProviderKind::Ollama,
        LlmProviderKind::Static,
    ];

    assert_eq!(kinds.len(), 4);
}

#[test]
fn env_credential_config_projects_to_credential_pool() {
    let credential = LlmProviderCredentialConfig::Env {
        names: vec![
            "OPENAI_API_KEY".to_string(),
            "OPENAI_API_KEY_BACKUP".to_string(),
        ],
    };

    let pool: CredentialPool = credential.to_credential_pool().unwrap();

    assert_eq!(pool.len(), 2);
    assert_eq!(
        pool.next_ref().unwrap(),
        CredentialRef::Env {
            name: "OPENAI_API_KEY".to_string()
        }
    );
}

#[test]
fn unauthenticated_provider_uses_none_credential() {
    let credential = LlmProviderCredentialConfig::None;
    let pool = credential.to_credential_pool().unwrap();

    assert_eq!(pool.len(), 1);
    assert_eq!(pool.next_ref().unwrap(), CredentialRef::None);
}

#[test]
fn capabilities_default_to_text_only_non_streaming() {
    let capabilities = LlmCapabilities::default();

    assert!(capabilities.text);
    assert!(!capabilities.tool_calling);
    assert!(!capabilities.streaming);
    assert!(!capabilities.vision);
}

#[test]
fn inline_secret_credential_debug_is_redacted() {
    let credential = LlmProviderCredentialConfig::InlineSecret {
        value: "sk-config-secret".to_string(),
    };

    let debug = format!("{credential:?}");

    assert!(!debug.contains("sk-config-secret"));
    assert!(debug.contains("[REDACTED]"));
}

#[test]
fn provider_config_supports_bounded_request_defaults() {
    let config = LlmProviderConfig {
        id: "openai-primary".to_string(),
        kind: LlmProviderKind::OpenAiCompatible,
        endpoint: Some("https://api.openai.example/v1".to_string()),
        default_model: Some("gpt-4o-mini".to_string()),
        credential: LlmProviderCredentialConfig::Env {
            names: vec!["OPENAI_API_KEY".to_string()],
        },
        capabilities: LlmCapabilities::default(),
        defaults: LlmProviderRequestDefaults {
            timeout_ms: Some(30_000),
            stream_timeout_ms: Some(60_000),
            max_retries: Some(2),
            response_format_json_object: Some(true),
            provider_option_allowlist: vec!["reasoning_effort".to_string()],
            ..LlmProviderRequestDefaults::default()
        },
    };

    assert_eq!(config.defaults.timeout_ms, Some(30_000));
    assert_eq!(config.defaults.stream_timeout_ms, Some(60_000));
    assert_eq!(
        config.defaults.provider_option_allowlist,
        vec!["reasoning_effort".to_string()]
    );
}

#[test]
fn provider_option_allowlist_accepts_provider_wire_keys() {
    let mut config = LlmRuntimeConfig {
        providers: vec![provider_config("openai-primary")],
        profiles: vec![profile_config("default", "openai-primary")],
    };
    config.providers[0].defaults.provider_option_allowlist = vec![
        "reasoning_effort".to_string(),
        "top_k".to_string(),
        "anthropic-beta".to_string(),
    ];

    validate_runtime_config(&config).unwrap();
}

#[test]
fn provider_option_allowlist_rejects_scope_creep_and_invalid_keys() {
    let invalid_keys = [
        "",
        " reasoning_effort",
        "reasoning_effort ",
        "Reasoning_effort",
        "catalog",
        "cost",
        "marketplace",
        "ranking",
        "tui",
        "trust",
        "readiness",
    ];

    for invalid_key in invalid_keys {
        let mut config = LlmRuntimeConfig {
            providers: vec![provider_config("openai-primary")],
            profiles: vec![profile_config("default", "openai-primary")],
        };
        config.providers[0].defaults.provider_option_allowlist = vec![invalid_key.to_string()];

        assert_eq!(
            validate_runtime_config(&config),
            Err(RuntimeConfigError::InvalidProviderDefault {
                provider_id: "openai-primary".to_string(),
                field: "provider_option_allowlist",
            }),
            "invalid key should be rejected: {invalid_key}"
        );
    }
}

#[test]
fn route_config_projects_to_runtime_route() {
    let route_config = LlmProfileRouteConfig {
        route_id: "primary".to_string(),
        provider_id: "openai-primary".to_string(),
        model: Some("gpt-4o-mini".to_string()),
    };

    let route = route_config.to_route("gpt-default").unwrap();

    assert_eq!(route.route_id, "primary");
    assert_eq!(route.provider_id, "openai-primary");
    assert_eq!(route.model, "gpt-4o-mini");
}

#[test]
fn route_config_uses_default_model_when_model_is_omitted() {
    let route_config = LlmProfileRouteConfig {
        route_id: "primary".to_string(),
        provider_id: "openai-primary".to_string(),
        model: None,
    };

    assert_eq!(
        route_config.to_route("gpt-default").unwrap().model,
        "gpt-default"
    );
}

#[test]
fn fallback_policy_config_projects_to_runtime_policy() {
    let config = LlmFallbackPolicyConfig {
        max_attempts_per_route: Some(3),
        base_backoff_ms: Some(25),
        max_backoff_ms: Some(250),
        suppress_ttl_ms: Some(60_000),
        fallback_on_invalid_request: Some(true),
        revert_after_ttl_ms: Some(300_000),
        ..LlmFallbackPolicyConfig::default()
    };

    let policy: LlmFallbackPolicy = config.into_policy();

    assert_eq!(policy.max_attempts_per_route, 3);
    assert_eq!(policy.base_backoff_ms, 25);
    assert_eq!(policy.max_backoff_ms, 250);
    assert_eq!(policy.suppress_ttl_ms, 60_000);
    assert!(policy.fallback_on_invalid_request);
    assert_eq!(
        policy.revert_policy,
        FallbackRevertPolicy::AfterTtlMs(300_000)
    );
}

#[test]
fn validates_v0_4_8_runtime_policy_and_transport_default_fields() {
    use taiyi_llm_config::{LlmBackoffConfig, LlmCredentialCooldownConfig};

    let mut config = LlmRuntimeConfig {
        providers: vec![provider_config("p")],
        profiles: vec![profile_config("main", "p")],
    };
    config.providers[0].defaults.connect_timeout_ms = Some(5_000);
    config.providers[0].defaults.stream_idle_timeout_ms = Some(15_000);
    config.providers[0].defaults.include_stream_usage = Some(false);
    config.profiles[0].fallback_policy.total_timeout_ms = Some(60_000);
    config.profiles[0].fallback_policy.max_concurrent_requests = Some(8);
    config.profiles[0].fallback_policy.credential_cooldown = Some(LlmCredentialCooldownConfig {
        rate_limit_cooldown_ms: Some(30_000),
        auth_rejected_cooldown_ms: Some(60_000),
    });
    config.profiles[0].fallback_policy.backoff = Some(LlmBackoffConfig::ExponentialWithJitter {
        base_ms: 100,
        max_ms: 1_000,
        jitter_ratio_bps: 5_000,
    });
    config.profiles[0].fallback_policy.half_open_probe = Some(true);
    validate_runtime_config(&config).unwrap();

    // Invalid total_timeout_ms = 0
    let mut bad = config.clone();
    bad.profiles[0].fallback_policy.total_timeout_ms = Some(0);
    assert_eq!(
        validate_runtime_config(&bad),
        Err(RuntimeConfigError::InvalidFallbackPolicy {
            profile_id: "main".into(),
            field: "total_timeout_ms",
        })
    );

    // Invalid backoff jitter > 10_000
    let mut bad = config.clone();
    bad.profiles[0].fallback_policy.backoff = Some(LlmBackoffConfig::ExponentialWithJitter {
        base_ms: 100,
        max_ms: 1_000,
        jitter_ratio_bps: 10_001,
    });
    assert_eq!(
        validate_runtime_config(&bad),
        Err(RuntimeConfigError::InvalidFallbackPolicy {
            profile_id: "main".into(),
            field: "backoff",
        })
    );

    // stream_idle_timeout_ms without streaming capability
    let mut bad = config.clone();
    bad.providers[0].capabilities.streaming = false;
    assert_eq!(
        validate_runtime_config(&bad),
        Err(RuntimeConfigError::UnsupportedProviderDefault {
            provider_id: "p".into(),
            field: "stream_idle_timeout_ms",
            capability: "streaming",
        })
    );

    // max_concurrent_requests above Semaphore::MAX_PERMITS is rejected
    let mut bad = config.clone();
    bad.profiles[0].fallback_policy.max_concurrent_requests =
        Some(taiyi_llm_reliable::MAX_CONCURRENT_REQUESTS + 1);
    assert_eq!(
        validate_runtime_config(&bad),
        Err(RuntimeConfigError::InvalidFallbackPolicy {
            profile_id: "main".into(),
            field: "max_concurrent_requests",
        })
    );

    // Non-consuming &self projection helpers work without dropping fields
    let fp = &config.profiles[0].fallback_policy;
    assert_eq!(fp.to_policy().max_attempts_per_route, 2);
    assert!(matches!(
        fp.to_backoff_strategy(),
        taiyi_llm_reliable::BackoffStrategy::ExponentialWithJitter {
            base_ms: 100,
            max_ms: 1_000,
            jitter_ratio_bps: 5_000,
        }
    ));
    assert_eq!(
        fp.to_credential_cooldown_policy()
            .unwrap()
            .rate_limit_cooldown_ms,
        30_000
    );
}

#[test]
fn json_runtime_config_supports_all_six_provider_kinds_and_openai_responses_alias() {
    let raw = r#"{
        "providers": [
            {
                "id": "resp-canonical",
                "kind": "open_ai_responses",
                "endpoint": "https://api.openai.com/v1",
                "default_model": "gpt-5",
                "credential": { "type": "env", "names": ["OPENAI_API_KEY"] },
                "capabilities": { "text": true, "tool_calling": true, "json_object": true, "streaming": true, "vision": true }
            },
            {
                "id": "resp-alias",
                "kind": "openai_responses",
                "endpoint": "https://api.openai.com/v1",
                "default_model": "gpt-5",
                "credential": { "type": "env", "names": ["OPENAI_API_KEY"] },
                "capabilities": { "text": true, "tool_calling": true, "json_object": true, "streaming": true, "vision": true }
            },
            {
                "id": "gemini-native",
                "kind": "gemini",
                "endpoint": "https://generativelanguage.googleapis.com/v1beta",
                "default_model": "gemini-2.5-pro",
                "credential": { "type": "env", "names": ["GEMINI_API_KEY"] },
                "capabilities": { "text": true, "tool_calling": true, "json_object": true, "streaming": true, "vision": true }
            }
        ],
        "profiles": [
            {
                "id": "native",
                "routes": [
                    { "route_id": "r1", "provider_id": "resp-canonical", "model": null },
                    { "route_id": "r2", "provider_id": "gemini-native", "model": null }
                ],
                "fallback_profile_ids": [],
                "fallback_policy": {},
                "required_capabilities": { "text": true, "tool_calling": true, "json_object": true, "streaming": true, "vision": true }
            }
        ]
    }"#;

    let config: LlmRuntimeConfig = serde_json::from_str(raw).expect("valid json runtime config");
    validate_runtime_config(&config).expect("runtime config should validate");
    assert_eq!(config.providers[0].kind, LlmProviderKind::OpenAiResponses);
    assert_eq!(config.providers[1].kind, LlmProviderKind::OpenAiResponses);
    assert_eq!(config.providers[2].kind, LlmProviderKind::Gemini);

    for (kind, canonical) in [
        (LlmProviderKind::OpenAiCompatible, "\"open_ai_compatible\""),
        (LlmProviderKind::OpenAiResponses, "\"open_ai_responses\""),
        (LlmProviderKind::Anthropic, "\"anthropic\""),
        (LlmProviderKind::Gemini, "\"gemini\""),
        (LlmProviderKind::Ollama, "\"ollama\""),
        (LlmProviderKind::Static, "\"static\""),
    ] {
        assert_eq!(serde_json::to_string(&kind).unwrap(), canonical);
        assert_eq!(
            serde_json::from_str::<LlmProviderKind>(canonical).unwrap(),
            kind
        );
    }
}
