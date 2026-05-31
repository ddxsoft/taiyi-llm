use taiyi_llm_config::{
    LlmCapabilities, LlmProviderCredentialConfig, LlmProviderKind,
};
use taiyi_llm_reliable::{CredentialPool, CredentialRef};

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
