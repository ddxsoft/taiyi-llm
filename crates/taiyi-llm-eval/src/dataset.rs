use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use taiyi_llm_core::LlmRequest;
use taiyi_llm_observe::{
    redact_secrets_text, MAX_EVENT_TAGS, MAX_TAG_KEY_CHARS, MAX_TAG_VALUE_CHARS,
};

use crate::EvalError;

pub const EVAL_DATASET_SCHEMA_VERSION: u16 = 1;
pub const MAX_DATASET_CASES: usize = 10_000;

const FORBIDDEN_METADATA_KEYS: &[&str] = &[
    "auth",
    "prompt",
    "messages",
    "response",
    "completion",
    "content",
    "body",
    "raw_chunk",
    "trust",
    "readiness",
    "tui",
];

const FORBIDDEN_METADATA_SUBSTRINGS: &[&str] = &[
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "credential",
    "authorization",
    "bearer",
    "billing",
    "user_id",
    "tenant_id",
    "account_id",
    "private_key",
    "access_key",
    "cookie",
    "auth_header",
];

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskClass {
    JsonDecision,
    ToolCall,
    TextExtraction,
    StructuredSummary,
    Custom(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonFieldType {
    String,
    Number,
    Integer,
    Boolean,
    Array,
    Object,
    Null,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonFieldSpec {
    pub field_type: JsonFieldType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_values: Option<Vec<serde_json::Value>>,
}

/// Lightweight flat top-level JSON object schema specification.
///
/// Validates root object keys, required presence, `additional_properties`, top-level
/// field types (`Integer` distinguished from general `Number`), and optional `allowed_values`.
/// Nested object/array item validation is intentionally out of scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonObjectSchema {
    #[serde(default)]
    pub required_keys: Vec<String>,
    #[serde(default)]
    pub properties: BTreeMap<String, JsonFieldSpec>,
    #[serde(default = "default_true")]
    pub additional_properties: bool,
}

fn default_true() -> bool {
    true
}

impl Default for JsonObjectSchema {
    fn default() -> Self {
        Self {
            required_keys: Vec::new(),
            properties: BTreeMap::new(),
            additional_properties: true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCallExpectation {
    pub name: String,
    #[serde(default)]
    pub required_args: Vec<String>,
    #[serde(default)]
    pub exact_args: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub arg_types: BTreeMap<String, JsonFieldType>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EvalExpectation {
    ExactMatch {
        expected: String,
        #[serde(default)]
        trim: bool,
        #[serde(default)]
        ignore_ascii_case: bool,
    },
    JsonSchema {
        schema: JsonObjectSchema,
        #[serde(default)]
        strip_code_fence: bool,
    },
    ToolCall {
        #[serde(default)]
        min_calls: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_calls: Option<usize>,
        #[serde(default)]
        required_calls: Vec<ToolCallExpectation>,
        #[serde(default)]
        forbidden_tools: Vec<String>,
        #[serde(default)]
        ordered: bool,
    },
    Custom {
        payload: serde_json::Value,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalCase {
    pub case_id: String,
    pub request: LlmRequest,
    pub expected: EvalExpectation,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalDataset {
    pub schema_version: u16,
    pub dataset_id: String,
    pub dataset_version: String,
    pub split: String,
    pub task_class: TaskClass,
    pub cases: Vec<EvalCase>,
}

pub fn parse_dataset_json(input: &str) -> Result<EvalDataset, EvalError> {
    let dataset: EvalDataset = serde_json::from_str(input).map_err(|err| EvalError::Codec {
        message: format!(
            "invalid eval dataset JSON at line {} column {}: {:?}",
            err.line(),
            err.column(),
            err.classify()
        ),
    })?;
    validate_dataset(&dataset)?;
    Ok(dataset)
}

pub fn validate_dataset(dataset: &EvalDataset) -> Result<(), EvalError> {
    if dataset.schema_version != EVAL_DATASET_SCHEMA_VERSION {
        return Err(EvalError::InvalidDataset {
            message: format!(
                "unsupported schema_version {} (expected {})",
                dataset.schema_version, EVAL_DATASET_SCHEMA_VERSION
            ),
        });
    }
    if dataset.dataset_id.trim().is_empty() {
        return Err(EvalError::InvalidDataset {
            message: "dataset_id must be non-empty".to_string(),
        });
    }
    if dataset.dataset_version.trim().is_empty() {
        return Err(EvalError::InvalidDataset {
            message: "dataset_version must be non-empty".to_string(),
        });
    }
    if dataset.split.trim().is_empty() {
        return Err(EvalError::InvalidDataset {
            message: "split must be non-empty".to_string(),
        });
    }
    if let TaskClass::Custom(name) = &dataset.task_class {
        if name.trim().is_empty() {
            return Err(EvalError::InvalidDataset {
                message: "custom task_class name must be non-empty".to_string(),
            });
        }
    }
    if dataset.cases.is_empty() {
        return Err(EvalError::InvalidDataset {
            message: "dataset must contain at least one case".to_string(),
        });
    }
    if dataset.cases.len() > MAX_DATASET_CASES {
        return Err(EvalError::InvalidDataset {
            message: format!(
                "dataset contains {} cases, exceeding maximum {}",
                dataset.cases.len(),
                MAX_DATASET_CASES
            ),
        });
    }

    let mut seen_ids = BTreeSet::new();
    for case in &dataset.cases {
        let trimmed_id = case.case_id.trim();
        if trimmed_id.is_empty() {
            return Err(EvalError::InvalidDataset {
                message: "case_id must be non-empty".to_string(),
            });
        }
        if !seen_ids.insert(trimmed_id) {
            let safe_id: String = redact_secrets_text(trimmed_id).chars().take(64).collect();
            return Err(EvalError::InvalidDataset {
                message: format!("duplicate case_id: {safe_id}"),
            });
        }
        if case.metadata.len() > MAX_EVENT_TAGS {
            return Err(EvalError::InvalidDataset {
                message: format!(
                    "case {trimmed_id} metadata exceeds maximum {MAX_EVENT_TAGS} entries"
                ),
            });
        }
        for (key, value) in &case.metadata {
            let normalized = key.trim().to_ascii_lowercase().replace(['-', '.'], "_");
            if normalized.is_empty()
                || key.chars().count() > MAX_TAG_KEY_CHARS
                || value.chars().count() > MAX_TAG_VALUE_CHARS
                || FORBIDDEN_METADATA_KEYS.contains(&normalized.as_str())
                || FORBIDDEN_METADATA_SUBSTRINGS
                    .iter()
                    .any(|needle| normalized.contains(needle))
            {
                return Err(EvalError::InvalidDataset {
                    message: format!("forbidden or invalid case metadata key in {trimmed_id}"),
                });
            }
            if redact_secrets_text(value) != *value {
                return Err(EvalError::InvalidDataset {
                    message: format!("case {trimmed_id} metadata value contains a secret pattern"),
                });
            }
        }
        match &case.expected {
            EvalExpectation::JsonSchema { schema, .. } => {
                if !schema.additional_properties {
                    for req_key in &schema.required_keys {
                        if !schema.properties.contains_key(req_key) {
                            return Err(EvalError::InvalidDataset {
                                message: format!(
                                    "case {trimmed_id} schema is unsatisfiable: required key '{req_key}' missing from properties with additional_properties=false"
                                ),
                            });
                        }
                    }
                }
                for (prop, spec) in &schema.properties {
                    if let Some(allowed) = &spec.allowed_values {
                        if allowed.is_empty() {
                            return Err(EvalError::InvalidDataset {
                                message: format!(
                                    "case {trimmed_id} schema property '{prop}' has empty allowed_values"
                                ),
                            });
                        }
                    }
                }
            }
            EvalExpectation::ToolCall {
                min_calls,
                max_calls,
                required_calls,
                forbidden_tools,
                ..
            } => {
                if let Some(max) = max_calls {
                    if *max < *min_calls {
                        return Err(EvalError::InvalidDataset {
                            message: format!(
                                "case {trimmed_id} has max_calls ({max}) < min_calls ({min_calls})"
                            ),
                        });
                    }
                    if required_calls.len() > *max {
                        return Err(EvalError::InvalidDataset {
                            message: format!(
                                "case {trimmed_id} has {} required calls exceeding max_calls ({max})",
                                required_calls.len()
                            ),
                        });
                    }
                }
                for call in required_calls {
                    if call.name.trim().is_empty() {
                        return Err(EvalError::InvalidDataset {
                            message: format!(
                                "case {trimmed_id} contains a required tool call with empty name"
                            ),
                        });
                    }
                    if forbidden_tools.iter().any(|f| f == &call.name) {
                        return Err(EvalError::InvalidDataset {
                            message: format!(
                                "case {trimmed_id} requires tool '{}' that is also forbidden",
                                call.name
                            ),
                        });
                    }
                }
            }
            EvalExpectation::ExactMatch { .. } | EvalExpectation::Custom { .. } => {}
        }
    }

    Ok(())
}
