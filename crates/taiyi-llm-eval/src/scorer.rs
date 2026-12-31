use std::sync::Arc;

use serde::{Deserialize, Serialize};
use taiyi_llm_core::{LlmContentBlock, LlmResponse, LlmToolCall};
use taiyi_llm_observe::redact_secrets_text;

use crate::{EvalCase, EvalError, EvalExpectation, JsonFieldType, ToolCallExpectation};

const MAX_SCORED_JSON_BYTES: usize = 1_048_576;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScorerKind {
    Deterministic,
    Human,
    ModelJudge,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScorerIdentity {
    pub scorer_id: String,
    pub scorer_version: String,
    pub kind: ScorerKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreResult {
    pub scorer: ScorerIdentity,
    pub passed: bool,
    pub score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    /// True whenever the score originates from a non-deterministic scorer (human or model judge).
    #[serde(default)]
    pub advisory_only: bool,
}

impl ScoreResult {
    /// Constructs a bounded score result.
    ///
    /// - Finite scores outside `0.0..=1.0` are clamped while preserving `passed`.
    /// - Non-finite scores (`NaN`, `±Inf`) are forced to `passed = false`, `score = 0.0`,
    ///   with a default failure reason if none was supplied.
    /// - `advisory_only` is automatically set to `true` for non-deterministic scorer kinds.
    pub fn new(
        scorer: ScorerIdentity,
        passed: bool,
        score: f64,
        failure_reason: Option<String>,
    ) -> Self {
        let advisory_only = scorer.kind != ScorerKind::Deterministic;
        let (safe_passed, safe_score, safe_reason) = if score.is_finite() {
            (passed, score.clamp(0.0, 1.0), failure_reason)
        } else {
            (
                false,
                0.0,
                failure_reason.or_else(|| Some("non-finite score".to_string())),
            )
        };
        Self {
            scorer,
            passed: safe_passed,
            score: safe_score,
            failure_reason: safe_reason,
            advisory_only,
        }
    }
}

pub trait EvalScorer: Send + Sync {
    fn identity(&self) -> ScorerIdentity;
    fn score(&self, case: &EvalCase, response: &LlmResponse) -> ScoreResult;
}

/// Deterministic exact text match scorer.
///
/// Multiple `LlmContentBlock::Text` blocks are joined with `"\n"`; `Thinking` and
/// `Image` blocks are ignored.
#[derive(Debug, Default, Clone, Copy)]
pub struct ExactMatchScorer;

impl EvalScorer for ExactMatchScorer {
    fn identity(&self) -> ScorerIdentity {
        ScorerIdentity {
            scorer_id: "exact_match".to_string(),
            scorer_version: "1.0.0".to_string(),
            kind: ScorerKind::Deterministic,
        }
    }

    fn score(&self, case: &EvalCase, response: &LlmResponse) -> ScoreResult {
        let id = self.identity();
        let EvalExpectation::ExactMatch {
            expected,
            trim,
            ignore_ascii_case,
        } = &case.expected
        else {
            return ScoreResult::new(
                id,
                false,
                0.0,
                Some("case expectation is not exact_match".to_string()),
            );
        };

        let raw_actual = extract_response_text(response);
        let actual_cmp = if *trim {
            raw_actual.trim()
        } else {
            raw_actual.as_str()
        };
        let expected_cmp = if *trim {
            expected.trim()
        } else {
            expected.as_str()
        };
        let matched = if *ignore_ascii_case {
            actual_cmp.eq_ignore_ascii_case(expected_cmp)
        } else {
            actual_cmp == expected_cmp
        };

        if matched {
            ScoreResult::new(id, true, 1.0, None)
        } else {
            ScoreResult::new(id, false, 0.0, Some("exact match mismatch".to_string()))
        }
    }
}

/// Deterministic JSON object schema scorer for structured decision outputs.
///
/// Multiple `LlmContentBlock::Text` blocks are joined with `"\n"`; `Thinking` and
/// `Image` blocks are ignored. When `strip_code_fence` is true, only bare ```` ``` ````
/// or ```` ```json ```` (case-insensitive) fences are stripped.
#[derive(Debug, Default, Clone, Copy)]
pub struct JsonSchemaScorer;

impl EvalScorer for JsonSchemaScorer {
    fn identity(&self) -> ScorerIdentity {
        ScorerIdentity {
            scorer_id: "json_schema".to_string(),
            scorer_version: "1.0.0".to_string(),
            kind: ScorerKind::Deterministic,
        }
    }

    fn score(&self, case: &EvalCase, response: &LlmResponse) -> ScoreResult {
        let id = self.identity();
        let EvalExpectation::JsonSchema {
            schema,
            strip_code_fence,
        } = &case.expected
        else {
            return ScoreResult::new(
                id,
                false,
                0.0,
                Some("case expectation is not json_schema".to_string()),
            );
        };

        // Check summed byte size before allocating/joining text blocks.
        if response_text_byte_len(response) > MAX_SCORED_JSON_BYTES {
            return ScoreResult::new(
                id,
                false,
                0.0,
                Some("response text exceeds maximum JSON scoring byte limit".to_string()),
            );
        }
        let raw_text = extract_response_text(response);
        let candidate = if *strip_code_fence {
            strip_markdown_json_fence(raw_text.trim())
        } else {
            raw_text.trim()
        };

        let parsed: serde_json::Value = match serde_json::from_str(candidate) {
            Ok(val) => val,
            Err(_) => {
                return ScoreResult::new(
                    id,
                    false,
                    0.0,
                    Some("response is not valid JSON".to_string()),
                );
            }
        };

        let Some(object) = parsed.as_object() else {
            return ScoreResult::new(
                id,
                false,
                0.0,
                Some("parsed JSON root must be an object".to_string()),
            );
        };

        for required in &schema.required_keys {
            if !object.contains_key(required) {
                return ScoreResult::new(
                    id,
                    false,
                    0.0,
                    Some(format!("missing required key: {required}")),
                );
            }
        }

        if !schema.additional_properties {
            for key in object.keys() {
                if !schema.properties.contains_key(key) {
                    let safe_key: String = redact_secrets_text(key).chars().take(64).collect();
                    return ScoreResult::new(
                        id,
                        false,
                        0.0,
                        Some(format!("unexpected additional key: {safe_key}")),
                    );
                }
            }
        }

        for (key, spec) in &schema.properties {
            let Some(val) = object.get(key) else {
                continue;
            };
            if !matches_json_type(val, spec.field_type) {
                return ScoreResult::new(
                    id,
                    false,
                    0.0,
                    Some(format!("key '{key}' has invalid type")),
                );
            }
            if let Some(allowed) = &spec.allowed_values {
                if !allowed
                    .iter()
                    .any(|candidate| json_value_matches(candidate, val, spec.field_type))
                {
                    return ScoreResult::new(
                        id,
                        false,
                        0.0,
                        Some(format!("key '{key}' value is not in allowed set")),
                    );
                }
            }
        }

        ScoreResult::new(id, true, 1.0, None)
    }
}

/// Deterministic tool-call scorer for agentic tool invocation validation.
#[derive(Debug, Default, Clone, Copy)]
pub struct ToolCallScorer;

impl EvalScorer for ToolCallScorer {
    fn identity(&self) -> ScorerIdentity {
        ScorerIdentity {
            scorer_id: "tool_call".to_string(),
            scorer_version: "1.0.0".to_string(),
            kind: ScorerKind::Deterministic,
        }
    }

    fn score(&self, case: &EvalCase, response: &LlmResponse) -> ScoreResult {
        let id = self.identity();
        let EvalExpectation::ToolCall {
            min_calls,
            max_calls,
            required_calls,
            forbidden_tools,
            ordered,
        } = &case.expected
        else {
            return ScoreResult::new(
                id,
                false,
                0.0,
                Some("case expectation is not tool_call".to_string()),
            );
        };

        let calls = &response.message.tool_calls;
        if calls.len() < *min_calls {
            return ScoreResult::new(
                id,
                false,
                0.0,
                Some(format!(
                    "tool call count {} is below minimum {}",
                    calls.len(),
                    min_calls
                )),
            );
        }
        if let Some(max) = max_calls {
            if calls.len() > *max {
                return ScoreResult::new(
                    id,
                    false,
                    0.0,
                    Some(format!(
                        "tool call count {} exceeds maximum {}",
                        calls.len(),
                        max
                    )),
                );
            }
        }
        for call in calls {
            if forbidden_tools.iter().any(|f| f == &call.name) {
                let safe_name: String = redact_secrets_text(&call.name).chars().take(64).collect();
                return ScoreResult::new(
                    id,
                    false,
                    0.0,
                    Some(format!("invoked forbidden tool: {safe_name}")),
                );
            }
        }

        if *ordered {
            let mut cursor = 0usize;
            for req in required_calls {
                let mut matched = false;
                while cursor < calls.len() {
                    let candidate = &calls[cursor];
                    cursor += 1;
                    if tool_call_matches(candidate, req) {
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    return ScoreResult::new(
                        id,
                        false,
                        0.0,
                        Some(format!("missing ordered required tool call: {}", req.name)),
                    );
                }
            }
        } else if let Some(unmatched_name) =
            find_unmatched_bipartite_requirement(required_calls, calls)
        {
            return ScoreResult::new(
                id,
                false,
                0.0,
                Some(format!("missing required tool call: {unmatched_name}")),
            );
        }

        ScoreResult::new(id, true, 1.0, None)
    }
}

/// Exact maximum bipartite matching (Kuhn's augmenting path DFS) so unordered
/// tool-call matching never suffers greedy false negatives when requirements overlap.
fn find_unmatched_bipartite_requirement<'a>(
    required: &'a [ToolCallExpectation],
    actual: &[LlmToolCall],
) -> Option<&'a str> {
    let mut match_actual: Vec<Option<usize>> = vec![None; actual.len()];
    for (req_idx, req) in required.iter().enumerate() {
        let mut visited = vec![false; actual.len()];
        if !try_augment(req_idx, required, actual, &mut visited, &mut match_actual) {
            return Some(req.name.as_str());
        }
    }
    None
}

fn try_augment(
    req_idx: usize,
    required: &[ToolCallExpectation],
    actual: &[LlmToolCall],
    visited: &mut [bool],
    match_actual: &mut [Option<usize>],
) -> bool {
    let req = &required[req_idx];
    for (act_idx, call) in actual.iter().enumerate() {
        if visited[act_idx] || !tool_call_matches(call, req) {
            continue;
        }
        visited[act_idx] = true;
        match match_actual[act_idx] {
            None => {
                match_actual[act_idx] = Some(req_idx);
                return true;
            }
            Some(other_req) => {
                if try_augment(other_req, required, actual, visited, match_actual) {
                    match_actual[act_idx] = Some(req_idx);
                    return true;
                }
            }
        }
    }
    false
}

/// Automatically dispatches deterministic scoring based on each case's [`EvalExpectation`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ExpectationDispatchScorer;

impl EvalScorer for ExpectationDispatchScorer {
    fn identity(&self) -> ScorerIdentity {
        ScorerIdentity {
            scorer_id: "expectation_dispatch".to_string(),
            scorer_version: "1.0.0".to_string(),
            kind: ScorerKind::Deterministic,
        }
    }

    fn score(&self, case: &EvalCase, response: &LlmResponse) -> ScoreResult {
        match &case.expected {
            EvalExpectation::ExactMatch { .. } => ExactMatchScorer.score(case, response),
            EvalExpectation::JsonSchema { .. } => JsonSchemaScorer.score(case, response),
            EvalExpectation::ToolCall { .. } => ToolCallScorer.score(case, response),
            EvalExpectation::Custom { .. } => ScoreResult::new(
                self.identity(),
                false,
                0.0,
                Some("custom expectation requires a custom EvalScorer".to_string()),
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CompositeMode {
    AllMustPass,
    WeightedThreshold { weights: Vec<f64>, min_score: f64 },
}

/// Combines multiple scorers into a single deterministic or advisory aggregate score.
pub struct CompositeScorer {
    scorer_id: String,
    scorer_version: String,
    scorers: Vec<Arc<dyn EvalScorer>>,
    mode: CompositeMode,
}

impl CompositeScorer {
    pub fn new(
        scorer_id: impl Into<String>,
        scorer_version: impl Into<String>,
        scorers: Vec<Arc<dyn EvalScorer>>,
        mode: CompositeMode,
    ) -> Result<Self, EvalError> {
        let scorer_id = scorer_id.into();
        let scorer_version = scorer_version.into();
        if scorer_id.trim().is_empty() || scorer_version.trim().is_empty() {
            return Err(EvalError::InvalidConfig {
                message: "composite scorer id and version must be non-empty".to_string(),
            });
        }
        if scorers.is_empty() {
            return Err(EvalError::InvalidConfig {
                message: "composite scorer requires at least one child scorer".to_string(),
            });
        }
        if let CompositeMode::WeightedThreshold { weights, min_score } = &mode {
            if weights.len() != scorers.len() {
                return Err(EvalError::InvalidConfig {
                    message: "composite weights length must match scorers length".to_string(),
                });
            }
            if !min_score.is_finite() || !(0.0..=1.0).contains(min_score) {
                return Err(EvalError::InvalidConfig {
                    message: "composite min_score must be finite and in 0.0..=1.0".to_string(),
                });
            }
            let mut sum = 0.0;
            for &w in weights {
                if !w.is_finite() || w < 0.0 {
                    return Err(EvalError::InvalidConfig {
                        message: "composite weights must be finite and non-negative".to_string(),
                    });
                }
                sum += w;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(EvalError::InvalidConfig {
                    message: "composite weights sum must be finite and greater than zero"
                        .to_string(),
                });
            }
        }
        Ok(Self {
            scorer_id,
            scorer_version,
            scorers,
            mode,
        })
    }

    fn aggregate_kind_from_kinds(kinds: impl Iterator<Item = ScorerKind>) -> ScorerKind {
        let mut kind = ScorerKind::Deterministic;
        for child_kind in kinds {
            match child_kind {
                ScorerKind::ModelJudge => return ScorerKind::ModelJudge,
                ScorerKind::Human => kind = ScorerKind::Human,
                ScorerKind::Deterministic => {}
            }
        }
        kind
    }
}

impl EvalScorer for CompositeScorer {
    fn identity(&self) -> ScorerIdentity {
        ScorerIdentity {
            scorer_id: self.scorer_id.clone(),
            scorer_version: self.scorer_version.clone(),
            kind: Self::aggregate_kind_from_kinds(self.scorers.iter().map(|s| s.identity().kind)),
        }
    }

    fn score(&self, case: &EvalCase, response: &LlmResponse) -> ScoreResult {
        let results: Vec<ScoreResult> = self
            .scorers
            .iter()
            .map(|s| s.score(case, response))
            .collect();
        let runtime_kind = Self::aggregate_kind_from_kinds(
            self.scorers
                .iter()
                .map(|s| s.identity().kind)
                .chain(results.iter().map(|r| r.scorer.kind)),
        );
        let id = ScorerIdentity {
            scorer_id: self.scorer_id.clone(),
            scorer_version: self.scorer_version.clone(),
            kind: runtime_kind,
        };
        let advisory_only =
            id.kind != ScorerKind::Deterministic || results.iter().any(|r| r.advisory_only);

        let (passed, score, failure_reason) = match &self.mode {
            CompositeMode::AllMustPass => {
                let all_passed = results.iter().all(|r| r.passed);
                let mean = results
                    .iter()
                    .map(|r| {
                        if r.score.is_finite() {
                            r.score.clamp(0.0, 1.0)
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>()
                    / (results.len() as f64);
                let first_reason = results.iter().find_map(|r| {
                    if !r.passed {
                        r.failure_reason.clone().or_else(|| {
                            Some(format!("child scorer '{}' failed", r.scorer.scorer_id))
                        })
                    } else {
                        None
                    }
                });
                (all_passed, mean, first_reason)
            }
            CompositeMode::WeightedThreshold { weights, min_score } => {
                let weight_sum: f64 = weights.iter().sum();
                let weighted: f64 = results
                    .iter()
                    .zip(weights.iter())
                    .map(|(r, &w)| {
                        let s = if r.score.is_finite() {
                            r.score.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        s * w
                    })
                    .sum::<f64>()
                    / weight_sum;
                let passed = weighted >= *min_score;
                let reason = (!passed).then(|| {
                    format!("weighted score {weighted:.4} is below threshold {min_score:.4}")
                });
                (passed, weighted, reason)
            }
        };

        let mut out = ScoreResult::new(id, passed, score, failure_reason);
        out.advisory_only = advisory_only;
        out
    }
}

fn response_text_byte_len(response: &LlmResponse) -> usize {
    let mut total = 0usize;
    let mut count = 0usize;
    for block in &response.message.content {
        if let LlmContentBlock::Text(text) = block {
            if count > 0 {
                total = total.saturating_add(1); // "\n" separator
            }
            total = total.saturating_add(text.len());
            count += 1;
        }
    }
    total
}

fn extract_response_text(response: &LlmResponse) -> String {
    response
        .message
        .content
        .iter()
        .filter_map(|block| match block {
            LlmContentBlock::Text(text) => Some(text.as_str()),
            LlmContentBlock::Thinking(_) | LlmContentBlock::Image { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn strip_markdown_json_fence(input: &str) -> &str {
    let Some(rest) = input.strip_prefix("```") else {
        return input;
    };
    let Some(newline_idx) = rest.find('\n') else {
        return input;
    };
    let header = rest[..newline_idx].trim();
    if !header.is_empty() && !header.eq_ignore_ascii_case("json") {
        return input;
    }
    let after_header = &rest[newline_idx + 1..];
    after_header
        .trim_end()
        .strip_suffix("```")
        .map(str::trim)
        .unwrap_or(input)
}

fn matches_json_type(value: &serde_json::Value, expected: JsonFieldType) -> bool {
    match expected {
        JsonFieldType::String => value.is_string(),
        JsonFieldType::Number => value.is_number(),
        JsonFieldType::Integer => value.is_i64() || value.is_u64(),
        JsonFieldType::Boolean => value.is_boolean(),
        JsonFieldType::Array => value.is_array(),
        JsonFieldType::Object => value.is_object(),
        JsonFieldType::Null => value.is_null(),
    }
}

fn json_value_matches(
    expected: &serde_json::Value,
    actual: &serde_json::Value,
    field_type: JsonFieldType,
) -> bool {
    if field_type == JsonFieldType::Number {
        if let (Some(a), Some(b)) = (expected.as_f64(), actual.as_f64()) {
            return a == b;
        }
    }
    expected == actual
}

fn tool_call_matches(call: &LlmToolCall, expected: &ToolCallExpectation) -> bool {
    if call.name != expected.name {
        return false;
    }
    let Some(args) = call.arguments_json.as_object() else {
        return false;
    };
    for req_key in &expected.required_args {
        if !args.contains_key(req_key) {
            return false;
        }
    }
    for (key, expected_val) in &expected.exact_args {
        let Some(actual_val) = args.get(key) else {
            return false;
        };
        let is_match = match (
            expected.arg_types.get(key),
            expected_val.as_f64(),
            actual_val.as_f64(),
        ) {
            (Some(JsonFieldType::Number), Some(a), Some(b)) => a == b,
            _ => actual_val == expected_val,
        };
        if !is_match {
            return false;
        }
    }
    for (key, expected_type) in &expected.arg_types {
        let Some(val) = args.get(key) else {
            return false;
        };
        if !matches_json_type(val, *expected_type) {
            return false;
        }
    }
    true
}
