use std::fmt;

use serde::{Deserialize, Serialize};
use taiyi_llm_reliable::{CredentialPool, CredentialRef};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmProviderKind {
    OpenAiCompatible,
    #[serde(alias = "openai_responses")]
    OpenAiResponses,
    Anthropic,
    Gemini,
    Ollama,
    Static,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmRuntimeConfig {
    pub providers: Vec<LlmProviderConfig>,
    pub profiles: Vec<crate::profile::LlmProfileConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmProviderConfig {
    pub id: String,
    pub kind: LlmProviderKind,
    pub endpoint: Option<String>,
    pub default_model: Option<String>,
    pub credential: LlmProviderCredentialConfig,
    pub capabilities: LlmCapabilities,
    #[serde(default)]
    pub defaults: LlmProviderRequestDefaults,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LlmProviderRequestDefaults {
    pub timeout_ms: Option<u64>,
    pub stream_timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_idle_timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_stream_usage: Option<bool>,
    pub max_retries: Option<usize>,
    pub response_format_json_object: Option<bool>,
    #[serde(default)]
    pub provider_option_allowlist: Vec<String>,
}

#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "type")]
pub enum LlmProviderCredentialConfig {
    Env {
        names: Vec<String>,
    },
    InlineSecret {
        value: String,
    },
    #[default]
    None,
}

impl fmt::Debug for LlmProviderCredentialConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Env { names } => f.debug_struct("Env").field("names", names).finish(),
            Self::InlineSecret { .. } => f.write_str("InlineSecret([REDACTED])"),
            Self::None => f.write_str("None"),
        }
    }
}

impl LlmProviderCredentialConfig {
    pub fn to_credential_pool(&self) -> Result<CredentialPool, crate::RuntimeConfigError> {
        let refs = match self {
            Self::Env { names } => names
                .iter()
                .cloned()
                .map(|name| CredentialRef::Env { name })
                .collect(),
            Self::InlineSecret { value } => vec![CredentialRef::InlineSecret {
                value: value.clone(),
            }],
            Self::None => vec![CredentialRef::None],
        };

        Ok(CredentialPool::new(refs))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmCapabilities {
    pub text: bool,
    pub tool_calling: bool,
    pub json_object: bool,
    pub streaming: bool,
    pub vision: bool,
}

impl Default for LlmCapabilities {
    fn default() -> Self {
        Self {
            text: true,
            tool_calling: false,
            json_object: false,
            streaming: false,
            vision: false,
        }
    }
}
