use taiyi_llm_config::{
    LlmCapabilities, LlmProfileConfig, LlmProviderConfig, LlmProviderKind,
    LlmProviderRequestDefaults, LlmRuntimeConfig,
};

#[test]
fn config_public_api_is_importable() {
    let provider = LlmProviderConfig {
        id: "openai-primary".to_string(),
        kind: LlmProviderKind::OpenAiCompatible,
        endpoint: Some("https://api.openai.com/v1".to_string()),
        default_model: Some("gpt-4o-mini".to_string()),
        credential: Default::default(),
        capabilities: LlmCapabilities::default(),
        defaults: LlmProviderRequestDefaults {
            timeout_ms: Some(30_000),
            stream_timeout_ms: Some(60_000),
            max_retries: Some(2),
            response_format_json_object: Some(false),
            provider_option_allowlist: vec!["reasoning_effort".to_string()],
            ..LlmProviderRequestDefaults::default()
        },
    };

    let profile = LlmProfileConfig {
        id: "agent-default".to_string(),
        routes: Vec::new(),
        fallback_profile_ids: Vec::new(),
        fallback_policy: Default::default(),
        required_capabilities: LlmCapabilities::default(),
    };

    let config = LlmRuntimeConfig {
        providers: vec![provider],
        profiles: vec![profile],
    };

    assert_eq!(config.providers.len(), 1);
    assert_eq!(config.profiles.len(), 1);
}
