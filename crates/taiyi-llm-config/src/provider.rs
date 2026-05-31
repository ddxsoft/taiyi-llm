use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmProviderKind {
    OpenAiCompatible,
    Anthropic,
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
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "type")]
pub enum LlmProviderCredentialConfig {
    Env { names: Vec<String> },
    InlineSecret { value: String },
    None,
}

impl Default for LlmProviderCredentialConfig {
    fn default() -> Self {
        Self::None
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
