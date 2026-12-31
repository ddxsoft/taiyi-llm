use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::CatalogSource;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelModality {
    Text,
    Image,
    Audio,
    File,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelCapabilities {
    #[serde(default)]
    pub supports_tools: bool,
    #[serde(default)]
    pub supports_streaming: bool,
    #[serde(default)]
    pub supports_json_mode: bool,
    #[serde(default)]
    pub supports_structured_outputs: bool,
    #[serde(default)]
    pub supports_reasoning: bool,
    #[serde(default)]
    pub supports_prompt_caching: bool,
    #[serde(default)]
    pub supports_vision: bool,
    #[serde(default)]
    pub supports_image_input: bool,
    #[serde(default)]
    pub supports_audio_input: bool,
    #[serde(default)]
    pub supports_file_input: bool,
    #[serde(default)]
    pub supports_system_prompt: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelCatalogEntry {
    pub provider_id: String,
    pub model_id: String,
    pub display_name: String,
    pub context_window_tokens: Option<u32>,
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub input_modalities: Vec<ModelModality>,
    #[serde(default)]
    pub output_modalities: Vec<ModelModality>,
    #[serde(default)]
    pub capabilities: ModelCapabilities,
    #[serde(default)]
    pub cost: Option<crate::ModelCost>,
    pub source: Option<CatalogSource>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}
