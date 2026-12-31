#![cfg(feature = "yaml")]

use taiyi_llm_config::{
    parse_runtime_config_yaml_checked, validate_runtime_config, RuntimeConfigError,
};

#[test]
fn yaml_helper_parses_and_validates_runtime_config() {
    let yaml = r#"
providers:
  - id: openai-primary
    kind: open_ai_compatible
    endpoint: https://api.openai.com/v1
    default_model: gpt-4o-mini
    credential:
      type: env
      names:
        - OPENAI_API_KEY
    capabilities:
      text: true
      tool_calling: true
      json_object: true
      streaming: true
      vision: false
    defaults:
      timeout_ms: 30000
      stream_timeout_ms: 60000
      connect_timeout_ms: 5000
      stream_idle_timeout_ms: 15000
      include_stream_usage: false
      max_retries: 2
      response_format_json_object: true
      provider_option_allowlist:
        - reasoning_effort
profiles:
  - id: default
    routes:
      - route_id: primary
        provider_id: openai-primary
    fallback_profile_ids: []
    fallback_policy:
      max_attempts_per_route: 2
      total_timeout_ms: 60000
      max_concurrent_requests: 8
      half_open_probe: true
      backoff:
        strategy: exponential_with_jitter
        base_ms: 100
        max_ms: 2000
        jitter_ratio_bps: 5000
    required_capabilities:
      text: true
      tool_calling: false
      json_object: false
      streaming: false
      vision: false
"#;

    let config = parse_runtime_config_yaml_checked(yaml).unwrap();
    validate_runtime_config(&config).unwrap();
    assert_eq!(config.providers[0].id, "openai-primary");
    assert_eq!(config.providers[0].defaults.stream_timeout_ms, Some(60_000));
    assert_eq!(
        config.providers[0].defaults.stream_idle_timeout_ms,
        Some(15_000)
    );
    assert_eq!(
        config.providers[0].defaults.include_stream_usage,
        Some(false)
    );
    assert_eq!(
        config.profiles[0].fallback_policy.max_concurrent_requests,
        Some(8)
    );
    assert_eq!(
        config.profiles[0].fallback_policy.half_open_probe,
        Some(true)
    );
}

#[test]
fn yaml_checked_helper_returns_parse_error_variant() {
    let err = parse_runtime_config_yaml_checked("providers: [broken").unwrap_err();
    assert!(matches!(err, RuntimeConfigError::ParseError { .. }));
}
