use crate::{ModelCatalogEntry, ModelModality};

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CapabilityRequirement {
    pub needs_tools: bool,
    pub needs_streaming: bool,
    pub needs_json_mode: bool,
    pub needs_structured_outputs: bool,
    pub needs_reasoning: bool,
    pub needs_prompt_caching: bool,
    pub estimated_context_tokens: Option<u32>,
    pub required_input_modalities: Vec<ModelModality>,
    pub required_output_modalities: Vec<ModelModality>,
    pub needs_system_prompt: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CapabilityValidation {
    Supported,
    Unsupported {
        reasons: Vec<UnsupportedCapabilityReason>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UnsupportedCapabilityReason {
    ToolsUnsupported,
    StreamingUnsupported,
    JsonModeUnsupported,
    StructuredOutputsUnsupported,
    ReasoningUnsupported,
    PromptCachingUnsupported,
    SystemPromptUnsupported,
    ContextWindowUnknown {
        requested_tokens: u32,
    },
    ContextWindowExceeded {
        requested_tokens: u32,
        context_window_tokens: u32,
    },
    InputModalityUnsupported {
        modality: ModelModality,
    },
    OutputModalityUnsupported {
        modality: ModelModality,
    },
}

pub fn validate_model_capabilities(
    model: &ModelCatalogEntry,
    requirement: &CapabilityRequirement,
) -> CapabilityValidation {
    let mut reasons = Vec::new();

    if requirement.needs_tools && !model.capabilities.supports_tools {
        reasons.push(UnsupportedCapabilityReason::ToolsUnsupported);
    }
    if requirement.needs_streaming && !model.capabilities.supports_streaming {
        reasons.push(UnsupportedCapabilityReason::StreamingUnsupported);
    }
    if requirement.needs_json_mode && !model.capabilities.supports_json_mode {
        reasons.push(UnsupportedCapabilityReason::JsonModeUnsupported);
    }
    if requirement.needs_structured_outputs && !model.capabilities.supports_structured_outputs {
        reasons.push(UnsupportedCapabilityReason::StructuredOutputsUnsupported);
    }
    if requirement.needs_reasoning && !model.capabilities.supports_reasoning {
        reasons.push(UnsupportedCapabilityReason::ReasoningUnsupported);
    }
    if requirement.needs_prompt_caching && !model.capabilities.supports_prompt_caching {
        reasons.push(UnsupportedCapabilityReason::PromptCachingUnsupported);
    }
    if requirement.needs_system_prompt && !model.capabilities.supports_system_prompt {
        reasons.push(UnsupportedCapabilityReason::SystemPromptUnsupported);
    }

    if let Some(requested_tokens) = requirement.estimated_context_tokens {
        match model.context_window_tokens {
            Some(context_window_tokens) if requested_tokens > context_window_tokens => {
                reasons.push(UnsupportedCapabilityReason::ContextWindowExceeded {
                    requested_tokens,
                    context_window_tokens,
                });
            }
            None => {
                reasons.push(UnsupportedCapabilityReason::ContextWindowUnknown { requested_tokens })
            }
            _ => {}
        }
    }

    for modality in &requirement.required_input_modalities {
        if !model.input_modalities.contains(modality) {
            reasons.push(UnsupportedCapabilityReason::InputModalityUnsupported {
                modality: modality.clone(),
            });
        }
    }

    for modality in &requirement.required_output_modalities {
        if !model.output_modalities.contains(modality) {
            reasons.push(UnsupportedCapabilityReason::OutputModalityUnsupported {
                modality: modality.clone(),
            });
        }
    }

    if reasons.is_empty() {
        CapabilityValidation::Supported
    } else {
        CapabilityValidation::Unsupported { reasons }
    }
}
