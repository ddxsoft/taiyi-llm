#![cfg(feature = "yaml")]

use taiyi_llm_config::{parse_runtime_config_yaml, validate_runtime_config};

#[test]
fn yaml_helper_parses_runtime_config() {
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
      streaming: false
      vision: false
profiles:
  - id: default
    routes:
      - route_id: primary
        provider_id: openai-primary
    fallback_profile_ids: []
    fallback_policy:
      max_attempts_per_route: 2
    required_capabilities:
      text: true
      tool_calling: false
      json_object: false
      streaming: false
      vision: false
"#;

    let config = parse_runtime_config_yaml(yaml).unwrap();
    validate_runtime_config(&config).unwrap();
    assert_eq!(config.providers[0].id, "openai-primary");
}
