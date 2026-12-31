use std::{collections::BTreeMap, sync::Arc};

use taiyi_llm_core::{LlmAssistantMessage, LlmContentBlock, LlmRequest, LlmResponse, LlmToolCall};
use taiyi_llm_eval::{
    parse_dataset_json, validate_dataset, CompositeMode, CompositeScorer, EvalCase, EvalDataset,
    EvalError, EvalExpectation, EvalScorer, ExactMatchScorer, ExpectationDispatchScorer,
    JsonFieldSpec, JsonFieldType, JsonObjectSchema, JsonSchemaScorer, ScoreResult, ScorerIdentity,
    ScorerKind, TaskClass, ToolCallExpectation, ToolCallScorer, EVAL_DATASET_SCHEMA_VERSION,
};

fn text_response(text: &str) -> LlmResponse {
    LlmResponse {
        message: LlmAssistantMessage {
            content: vec![LlmContentBlock::Text(text.to_string())],
            tool_calls: Vec::new(),
        },
        usage: None,
        finish_reason: None,
        raw_provider_response: None,
    }
}

fn tool_response(calls: Vec<LlmToolCall>) -> LlmResponse {
    LlmResponse {
        message: LlmAssistantMessage {
            content: Vec::new(),
            tool_calls: calls,
        },
        usage: None,
        finish_reason: None,
        raw_provider_response: None,
    }
}

fn base_case(case_id: &str, expected: EvalExpectation) -> EvalCase {
    EvalCase {
        case_id: case_id.to_string(),
        request: LlmRequest::default(),
        expected,
        metadata: BTreeMap::new(),
    }
}

#[test]
fn dataset_validation_rejects_invalid_and_forbidden_metadata_and_redacts_codec_errors() {
    let malformed = "{bad json sk-super-secret-value}";
    let err = parse_dataset_json(malformed).unwrap_err();
    assert!(matches!(err, EvalError::Codec { .. }));
    assert!(!err.to_string().contains("sk-super-secret-value"));

    let mut valid = EvalDataset {
        schema_version: EVAL_DATASET_SCHEMA_VERSION,
        dataset_id: "ds".to_string(),
        dataset_version: "1.0.0".to_string(),
        split: "dev".to_string(),
        task_class: TaskClass::JsonDecision,
        cases: vec![base_case(
            "c1",
            EvalExpectation::ExactMatch {
                expected: "ok".to_string(),
                trim: true,
                ignore_ascii_case: false,
            },
        )],
    };
    validate_dataset(&valid).unwrap();

    // Unsupported schema version
    let mut bad = valid.clone();
    bad.schema_version = 99;
    assert!(matches!(
        validate_dataset(&bad),
        Err(EvalError::InvalidDataset { .. })
    ));

    // Empty dataset_id / version / split / custom task_class / cases
    bad = valid.clone();
    bad.dataset_id = "  ".to_string();
    assert!(validate_dataset(&bad).is_err());

    bad = valid.clone();
    bad.task_class = TaskClass::Custom(" ".to_string());
    assert!(validate_dataset(&bad).is_err());

    bad = valid.clone();
    bad.cases.clear();
    assert!(validate_dataset(&bad).is_err());

    // Duplicate case_id
    bad = valid.clone();
    bad.cases.push(valid.cases[0].clone());
    assert!(validate_dataset(&bad).is_err());

    // Forbidden metadata key with separator normalization
    bad = valid.clone();
    bad.cases[0]
        .metadata
        .insert("openai-api-key".to_string(), "x".to_string());
    assert!(validate_dataset(&bad).is_err());

    // max_calls < min_calls
    valid.cases[0].expected = EvalExpectation::ToolCall {
        min_calls: 2,
        max_calls: Some(1),
        required_calls: Vec::new(),
        forbidden_tools: Vec::new(),
        ordered: false,
    };
    assert!(validate_dataset(&valid).is_err());

    // empty required tool name
    valid.cases[0].expected = EvalExpectation::ToolCall {
        min_calls: 1,
        max_calls: Some(2),
        required_calls: vec![ToolCallExpectation {
            name: "  ".to_string(),
            ..Default::default()
        }],
        forbidden_tools: Vec::new(),
        ordered: false,
    };
    assert!(validate_dataset(&valid).is_err());
}

#[test]
fn exact_match_scorer_handles_trim_and_case_flags() {
    let case = base_case(
        "em1",
        EvalExpectation::ExactMatch {
            expected: "Proceed".to_string(),
            trim: true,
            ignore_ascii_case: true,
        },
    );
    assert!(
        ExactMatchScorer
            .score(&case, &text_response("  proceed \n"))
            .passed
    );

    let strict_case = base_case(
        "em2",
        EvalExpectation::ExactMatch {
            expected: "Proceed".to_string(),
            trim: false,
            ignore_ascii_case: false,
        },
    );
    assert!(
        !ExactMatchScorer
            .score(&strict_case, &text_response(" proceed"))
            .passed
    );
    assert!(
        ExactMatchScorer
            .score(&strict_case, &text_response("Proceed"))
            .passed
    );
}

#[test]
fn json_schema_scorer_validates_fences_required_additional_types_enums_and_size_limit() {
    let mut properties = BTreeMap::new();
    properties.insert(
        "action".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::String,
            allowed_values: Some(vec![
                serde_json::json!("proceed"),
                serde_json::json!("reject"),
            ]),
        },
    );
    properties.insert(
        "retries".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::Integer,
            allowed_values: None,
        },
    );
    properties.insert(
        "confidence".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::Number,
            allowed_values: None,
        },
    );
    let schema = JsonObjectSchema {
        required_keys: vec!["action".to_string(), "retries".to_string()],
        properties,
        additional_properties: false,
    };
    let case = base_case(
        "js1",
        EvalExpectation::JsonSchema {
            schema,
            strip_code_fence: true,
        },
    );

    // Valid fenced JSON
    let fenced = "```json\n{\"action\":\"proceed\",\"retries\":2,\"confidence\":0.85}\n```";
    assert!(JsonSchemaScorer.score(&case, &text_response(fenced)).passed);

    // Missing required key
    assert!(
        !JsonSchemaScorer
            .score(&case, &text_response(r#"{"action":"proceed"}"#))
            .passed
    );
    // Unexpected extra key
    assert!(
        !JsonSchemaScorer
            .score(
                &case,
                &text_response(r#"{"action":"proceed","retries":1,"extra":true}"#)
            )
            .passed
    );
    // Float rejected where integer required
    assert!(
        !JsonSchemaScorer
            .score(
                &case,
                &text_response(r#"{"action":"proceed","retries":1.5}"#)
            )
            .passed
    );
    // Enum mismatch
    assert!(
        !JsonSchemaScorer
            .score(&case, &text_response(r#"{"action":"maybe","retries":1}"#))
            .passed
    );
    // Root non-object rejected
    assert!(
        !JsonSchemaScorer
            .score(&case, &text_response(r#"[1,2,3]"#))
            .passed
    );
    // Oversized JSON rejected cleanly
    let huge = "x".repeat(1_048_577);
    let huge_res = JsonSchemaScorer.score(&case, &text_response(&huge));
    assert!(!huge_res.passed);
    assert!(huge_res.failure_reason.unwrap().contains("byte limit"));
}

#[test]
fn tool_call_scorer_enforces_ordered_duplicate_consumption_forbidden_and_arg_checks() {
    // 1. Unordered duplicate required calls must consume distinct actual calls.
    let dup_case = base_case(
        "tc_dup",
        EvalExpectation::ToolCall {
            min_calls: 1,
            max_calls: Some(3),
            required_calls: vec![
                ToolCallExpectation {
                    name: "read_file".to_string(),
                    required_args: vec!["path".to_string()],
                    ..Default::default()
                },
                ToolCallExpectation {
                    name: "read_file".to_string(),
                    required_args: vec!["path".to_string()],
                    ..Default::default()
                },
            ],
            forbidden_tools: vec!["delete_file".to_string()],
            ordered: false,
        },
    );
    let one_call = tool_response(vec![LlmToolCall {
        id: "1".to_string(),
        name: "read_file".to_string(),
        arguments_json: serde_json::json!({ "path": "a.rs" }),
    }]);
    assert!(!ToolCallScorer.score(&dup_case, &one_call).passed);

    let two_calls = tool_response(vec![
        LlmToolCall {
            id: "1".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "a.rs" }),
        },
        LlmToolCall {
            id: "2".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "b.rs" }),
        },
    ]);
    assert!(ToolCallScorer.score(&dup_case, &two_calls).passed);

    // Forbidden tool fails even if required calls match
    let with_forbidden = tool_response(vec![
        LlmToolCall {
            id: "1".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "a.rs" }),
        },
        LlmToolCall {
            id: "2".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "b.rs" }),
        },
        LlmToolCall {
            id: "3".to_string(),
            name: "delete_file".to_string(),
            arguments_json: serde_json::json!({ "path": "c.rs" }),
        },
    ]);
    assert!(!ToolCallScorer.score(&dup_case, &with_forbidden).passed);

    // 2. Ordered matching + exact_args + arg_types
    let mut exact = BTreeMap::new();
    exact.insert("path".to_string(), serde_json::json!("README.md"));
    let mut types = BTreeMap::new();
    types.insert("line".to_string(), JsonFieldType::Integer);
    let ordered_case = base_case(
        "tc_ord",
        EvalExpectation::ToolCall {
            min_calls: 2,
            max_calls: Some(2),
            required_calls: vec![
                ToolCallExpectation {
                    name: "read_file".to_string(),
                    required_args: vec!["path".to_string()],
                    exact_args: exact.clone(),
                    arg_types: BTreeMap::new(),
                },
                ToolCallExpectation {
                    name: "edit_file".to_string(),
                    required_args: vec!["path".to_string(), "line".to_string()],
                    exact_args: exact,
                    arg_types: types,
                },
            ],
            forbidden_tools: Vec::new(),
            ordered: true,
        },
    );
    let reversed = tool_response(vec![
        LlmToolCall {
            id: "1".to_string(),
            name: "edit_file".to_string(),
            arguments_json: serde_json::json!({ "path": "README.md", "line": 3 }),
        },
        LlmToolCall {
            id: "2".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "README.md" }),
        },
    ]);
    assert!(!ToolCallScorer.score(&ordered_case, &reversed).passed);

    let float_line = tool_response(vec![
        LlmToolCall {
            id: "1".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "README.md" }),
        },
        LlmToolCall {
            id: "2".to_string(),
            name: "edit_file".to_string(),
            arguments_json: serde_json::json!({ "path": "README.md", "line": 3.5 }),
        },
    ]);
    assert!(!ToolCallScorer.score(&ordered_case, &float_line).passed);

    let right_order = tool_response(vec![
        LlmToolCall {
            id: "1".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "README.md" }),
        },
        LlmToolCall {
            id: "2".to_string(),
            name: "edit_file".to_string(),
            arguments_json: serde_json::json!({ "path": "README.md", "line": 3 }),
        },
    ]);
    assert!(ToolCallScorer.score(&ordered_case, &right_order).passed);
}

#[test]
fn composite_scorer_validates_config_propagates_advisory_and_clamps_non_finite_scores() {
    struct StubScorer {
        kind: ScorerKind,
        score: f64,
        passed: bool,
    }
    impl EvalScorer for StubScorer {
        fn identity(&self) -> ScorerIdentity {
            ScorerIdentity {
                scorer_id: "stub".to_string(),
                scorer_version: "0.1.0".to_string(),
                kind: self.kind,
            }
        }
        fn score(&self, _case: &EvalCase, _response: &LlmResponse) -> ScoreResult {
            ScoreResult::new(self.identity(), self.passed, self.score, None)
        }
    }

    // NaN / Inf score forced to failed=false, score=0.0
    let nan_res = ScoreResult::new(
        ScorerIdentity {
            scorer_id: "nan".to_string(),
            scorer_version: "1".to_string(),
            kind: ScorerKind::Deterministic,
        },
        true,
        f64::NAN,
        None,
    );
    assert!(!nan_res.passed);
    assert_eq!(nan_res.score, 0.0);

    // Invalid composite configs
    let det: Arc<dyn EvalScorer> = Arc::new(ExpectationDispatchScorer);
    assert!(CompositeScorer::new("", "1", vec![det.clone()], CompositeMode::AllMustPass).is_err());
    assert!(CompositeScorer::new("c", "1", vec![], CompositeMode::AllMustPass).is_err());
    assert!(CompositeScorer::new(
        "c",
        "1",
        vec![det.clone()],
        CompositeMode::WeightedThreshold {
            weights: vec![1.0, 2.0],
            min_score: 0.5,
        }
    )
    .is_err());
    assert!(CompositeScorer::new(
        "c",
        "1",
        vec![det.clone()],
        CompositeMode::WeightedThreshold {
            weights: vec![0.0],
            min_score: 0.5,
        }
    )
    .is_err());
    assert!(CompositeScorer::new(
        "c",
        "1",
        vec![det.clone()],
        CompositeMode::WeightedThreshold {
            weights: vec![1.0],
            min_score: f64::NAN,
        }
    )
    .is_err());

    // model_judge child propagates advisory_only = true and kind = ModelJudge
    let judge: Arc<dyn EvalScorer> = Arc::new(StubScorer {
        kind: ScorerKind::ModelJudge,
        score: 0.8,
        passed: true,
    });
    let pass_det: Arc<dyn EvalScorer> = Arc::new(StubScorer {
        kind: ScorerKind::Deterministic,
        score: 1.0,
        passed: true,
    });
    let comp = CompositeScorer::new(
        "combo",
        "1.0",
        vec![pass_det, judge],
        CompositeMode::WeightedThreshold {
            weights: vec![1.0, 1.0],
            min_score: 0.85,
        },
    )
    .unwrap();
    let case = base_case(
        "c",
        EvalExpectation::ExactMatch {
            expected: "ok".to_string(),
            trim: false,
            ignore_ascii_case: false,
        },
    );
    let result = comp.score(&case, &text_response("ok"));
    assert!(result.passed);
    assert!(result.advisory_only);
    assert_eq!(result.scorer.kind, ScorerKind::ModelJudge);
    assert!((result.score - 0.9).abs() < 1e-9);
}

#[test]
fn dataset_validation_rejects_unsatisfiable_expectations_trimmed_dups_and_secret_metadata() {
    let valid_base = EvalDataset {
        schema_version: EVAL_DATASET_SCHEMA_VERSION,
        dataset_id: "ds".to_string(),
        dataset_version: "1.0.0".to_string(),
        split: "dev".to_string(),
        task_class: TaskClass::JsonDecision,
        cases: vec![base_case(
            "c1",
            EvalExpectation::ExactMatch {
                expected: "ok".to_string(),
                trim: true,
                ignore_ascii_case: false,
            },
        )],
    };

    // Trimmed duplicate case_id
    let mut bad = valid_base.clone();
    bad.cases.push(base_case(
        " c1 ",
        EvalExpectation::ExactMatch {
            expected: "ok".to_string(),
            trim: true,
            ignore_ascii_case: false,
        },
    ));
    assert!(validate_dataset(&bad).is_err());

    // Forbidden exact metadata keys
    for key in ["prompt", "auth"] {
        let mut bad = valid_base.clone();
        bad.cases[0]
            .metadata
            .insert(key.to_string(), "val".to_string());
        assert!(validate_dataset(&bad).is_err(), "key '{key}' should fail");
    }

    // Secret-like value in metadata
    let mut bad = valid_base.clone();
    bad.cases[0]
        .metadata
        .insert("note".to_string(), "sk-1234567890abcdef123456".to_string());
    assert!(validate_dataset(&bad).is_err());

    // > 16 metadata entries
    let mut bad = valid_base.clone();
    for i in 0..17 {
        bad.cases[0]
            .metadata
            .insert(format!("k{i}"), format!("v{i}"));
    }
    assert!(validate_dataset(&bad).is_err());

    // Unsatisfiable JsonSchema: additional_properties=false with required key missing from properties
    let mut bad = valid_base.clone();
    bad.cases[0].expected = EvalExpectation::JsonSchema {
        schema: JsonObjectSchema {
            required_keys: vec!["missing".to_string()],
            properties: BTreeMap::new(),
            additional_properties: false,
        },
        strip_code_fence: false,
    };
    assert!(validate_dataset(&bad).is_err());

    // Unsatisfiable JsonSchema: empty allowed_values
    let mut properties = BTreeMap::new();
    properties.insert(
        "action".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::String,
            allowed_values: Some(Vec::new()),
        },
    );
    let mut bad = valid_base.clone();
    bad.cases[0].expected = EvalExpectation::JsonSchema {
        schema: JsonObjectSchema {
            required_keys: vec!["action".to_string()],
            properties,
            additional_properties: false,
        },
        strip_code_fence: false,
    };
    assert!(validate_dataset(&bad).is_err());

    // Unsatisfiable ToolCall: required_calls.len() > max_calls
    let mut bad = valid_base.clone();
    bad.cases[0].expected = EvalExpectation::ToolCall {
        min_calls: 0,
        max_calls: Some(1),
        required_calls: vec![
            ToolCallExpectation {
                name: "a".to_string(),
                ..Default::default()
            },
            ToolCallExpectation {
                name: "b".to_string(),
                ..Default::default()
            },
        ],
        forbidden_tools: Vec::new(),
        ordered: false,
    };
    assert!(validate_dataset(&bad).is_err());

    // Unsatisfiable ToolCall: tool both required and forbidden
    let mut bad = valid_base;
    bad.cases[0].expected = EvalExpectation::ToolCall {
        min_calls: 1,
        max_calls: Some(2),
        required_calls: vec![ToolCallExpectation {
            name: "danger".to_string(),
            ..Default::default()
        }],
        forbidden_tools: vec!["danger".to_string()],
        ordered: false,
    };
    assert!(validate_dataset(&bad).is_err());
}

#[test]
fn json_schema_scorer_edge_cases_fences_numeric_equality_and_multi_block_size_limit() {
    let mut properties = BTreeMap::new();
    properties.insert(
        "score".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::Number,
            allowed_values: Some(vec![serde_json::json!(1), serde_json::json!(2.5)]),
        },
    );
    properties.insert(
        "count".to_string(),
        JsonFieldSpec {
            field_type: JsonFieldType::Integer,
            allowed_values: None,
        },
    );
    let schema = JsonObjectSchema {
        required_keys: vec!["score".to_string(), "count".to_string()],
        properties,
        additional_properties: false,
    };
    let case_fence = base_case(
        "js_edge_fence",
        EvalExpectation::JsonSchema {
            schema: schema.clone(),
            strip_code_fence: true,
        },
    );
    let case_no_fence = base_case(
        "js_edge_no_fence",
        EvalExpectation::JsonSchema {
            schema,
            strip_code_fence: false,
        },
    );

    // ```python fence must NOT be stripped
    assert!(
        !JsonSchemaScorer
            .score(
                &case_fence,
                &text_response("```python\n{\"score\":1.0,\"count\":2}\n```")
            )
            .passed
    );
    // ```JSON uppercase fence IS stripped, and Number allowed_values 1 matches 1.0
    assert!(
        JsonSchemaScorer
            .score(
                &case_fence,
                &text_response("```JSON\n{\"score\":1.0,\"count\":2}\n```")
            )
            .passed
    );
    // No-newline fence rejected
    assert!(
        !JsonSchemaScorer
            .score(
                &case_fence,
                &text_response("```{\"score\":1,\"count\":2}```")
            )
            .passed
    );
    // strip_code_fence: false rejects fenced JSON
    assert!(
        !JsonSchemaScorer
            .score(
                &case_no_fence,
                &text_response("```json\n{\"score\":1,\"count\":2}\n```")
            )
            .passed
    );
    // Trailing prose rejected
    assert!(
        !JsonSchemaScorer
            .score(
                &case_fence,
                &text_response("{\"score\":1,\"count\":2} trailing prose")
            )
            .passed
    );
    // Integer rejects 1.0
    assert!(
        !JsonSchemaScorer
            .score(&case_fence, &text_response(r#"{"score":1,"count":1.0}"#))
            .passed
    );

    // Pre-allocation byte-size check across multiple Text blocks (sum + '\n' > 1 MiB)
    let multi_block = LlmResponse {
        message: LlmAssistantMessage {
            content: vec![
                LlmContentBlock::Text("a".repeat(600_000)),
                LlmContentBlock::Text("b".repeat(500_000)),
            ],
            tool_calls: Vec::new(),
        },
        usage: None,
        finish_reason: None,
        raw_provider_response: None,
    };
    let res = JsonSchemaScorer.score(&case_fence, &multi_block);
    assert!(!res.passed);
    assert!(res.failure_reason.unwrap().contains("byte limit"));
}

#[test]
fn tool_call_scorer_uses_exact_bipartite_matching_and_rejects_non_object_args() {
    // Regression: greedy matching consumes read_file("a.rs") for the generic requirement,
    // leaving only read_file("b.rs") for the specific requirement. Exact bipartite matching passes!
    let mut exact_a = BTreeMap::new();
    exact_a.insert("path".to_string(), serde_json::json!("a.rs"));
    let bip_case = base_case(
        "tc_bip",
        EvalExpectation::ToolCall {
            min_calls: 2,
            max_calls: Some(2),
            required_calls: vec![
                ToolCallExpectation {
                    name: "read_file".to_string(),
                    required_args: vec!["path".to_string()],
                    ..Default::default()
                },
                ToolCallExpectation {
                    name: "read_file".to_string(),
                    required_args: vec!["path".to_string()],
                    exact_args: exact_a,
                    arg_types: BTreeMap::new(),
                },
            ],
            forbidden_tools: Vec::new(),
            ordered: false,
        },
    );
    let resp = tool_response(vec![
        LlmToolCall {
            id: "1".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "a.rs" }),
        },
        LlmToolCall {
            id: "2".to_string(),
            name: "read_file".to_string(),
            arguments_json: serde_json::json!({ "path": "b.rs" }),
        },
    ]);
    assert!(ToolCallScorer.score(&bip_case, &resp).passed);

    // Non-object arguments_json (null, [], "str") rejected even with no required_args
    let simple_case = base_case(
        "tc_obj",
        EvalExpectation::ToolCall {
            min_calls: 1,
            max_calls: Some(1),
            required_calls: vec![ToolCallExpectation {
                name: "ping".to_string(),
                ..Default::default()
            }],
            forbidden_tools: Vec::new(),
            ordered: false,
        },
    );
    for bad_args in [
        serde_json::json!(null),
        serde_json::json!([]),
        serde_json::json!("str"),
    ] {
        let bad_resp = tool_response(vec![LlmToolCall {
            id: "1".to_string(),
            name: "ping".to_string(),
            arguments_json: bad_args,
        }]);
        assert!(!ToolCallScorer.score(&simple_case, &bad_resp).passed);
    }

    // ordered: true allows extra intervening calls when max_calls permits
    let ordered_case = base_case(
        "tc_ord_intervening",
        EvalExpectation::ToolCall {
            min_calls: 2,
            max_calls: Some(4),
            required_calls: vec![
                ToolCallExpectation {
                    name: "step1".to_string(),
                    ..Default::default()
                },
                ToolCallExpectation {
                    name: "step2".to_string(),
                    ..Default::default()
                },
            ],
            forbidden_tools: Vec::new(),
            ordered: true,
        },
    );
    let intervening = tool_response(vec![
        LlmToolCall {
            id: "1".to_string(),
            name: "step1".to_string(),
            arguments_json: serde_json::json!({}),
        },
        LlmToolCall {
            id: "2".to_string(),
            name: "inspect".to_string(),
            arguments_json: serde_json::json!({}),
        },
        LlmToolCall {
            id: "3".to_string(),
            name: "step2".to_string(),
            arguments_json: serde_json::json!({}),
        },
    ]);
    assert!(ToolCallScorer.score(&ordered_case, &intervening).passed);
}

#[test]
fn composite_scorer_covers_all_must_pass_human_overflow_runtime_kind_and_custom_dispatch() {
    struct DynamicKindScorer;
    impl EvalScorer for DynamicKindScorer {
        fn identity(&self) -> ScorerIdentity {
            ScorerIdentity {
                scorer_id: "dyn".to_string(),
                scorer_version: "1".to_string(),
                kind: ScorerKind::Deterministic,
            }
        }
        fn score(&self, _case: &EvalCase, _response: &LlmResponse) -> ScoreResult {
            ScoreResult::new(
                ScorerIdentity {
                    scorer_id: "dyn".to_string(),
                    scorer_version: "1".to_string(),
                    kind: ScorerKind::ModelJudge,
                },
                true,
                0.7,
                None,
            )
        }
    }
    struct FixedScorer {
        id: &'static str,
        kind: ScorerKind,
        passed: bool,
        score: f64,
    }
    impl EvalScorer for FixedScorer {
        fn identity(&self) -> ScorerIdentity {
            ScorerIdentity {
                scorer_id: self.id.to_string(),
                scorer_version: "1".to_string(),
                kind: self.kind,
            }
        }
        fn score(&self, _case: &EvalCase, _response: &LlmResponse) -> ScoreResult {
            ScoreResult::new(self.identity(), self.passed, self.score, None)
        }
    }

    // Default failure reason on NaN / Inf
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let res = ScoreResult::new(
            ScorerIdentity {
                scorer_id: "nf".to_string(),
                scorer_version: "1".to_string(),
                kind: ScorerKind::Deterministic,
            },
            true,
            bad,
            None,
        );
        assert!(!res.passed);
        assert_eq!(res.score, 0.0);
        assert_eq!(res.failure_reason.as_deref(), Some("non-finite score"));
    }

    let case = base_case(
        "c",
        EvalExpectation::ExactMatch {
            expected: "ok".to_string(),
            trim: false,
            ignore_ascii_case: false,
        },
    );

    // Weight sum overflow (f64::MAX + f64::MAX = Inf) rejected
    let s1: Arc<dyn EvalScorer> = Arc::new(FixedScorer {
        id: "s1",
        kind: ScorerKind::Deterministic,
        passed: true,
        score: 1.0,
    });
    let s2: Arc<dyn EvalScorer> = Arc::new(FixedScorer {
        id: "s2",
        kind: ScorerKind::Deterministic,
        passed: false,
        score: 0.2,
    });
    assert!(CompositeScorer::new(
        "overflow",
        "1",
        vec![s1.clone(), s2.clone()],
        CompositeMode::WeightedThreshold {
            weights: vec![f64::MAX, f64::MAX],
            min_score: 0.5,
        }
    )
    .is_err());

    // AllMustPass failure reports child failure reason
    let all_fail = CompositeScorer::new(
        "all",
        "1",
        vec![s1.clone(), s2.clone()],
        CompositeMode::AllMustPass,
    )
    .unwrap();
    let res = all_fail.score(&case, &text_response("ok"));
    assert!(!res.passed);
    assert!(!res.advisory_only);
    assert!(res.failure_reason.unwrap().contains("s2"));

    // AllMustPass all passing + Human kind propagation
    let human: Arc<dyn EvalScorer> = Arc::new(FixedScorer {
        id: "human",
        kind: ScorerKind::Human,
        passed: true,
        score: 1.0,
    });
    let all_human = CompositeScorer::new(
        "all_h",
        "1",
        vec![s1.clone(), human],
        CompositeMode::AllMustPass,
    )
    .unwrap();
    let res_h = all_human.score(&case, &text_response("ok"));
    assert!(res_h.passed);
    assert!(res_h.advisory_only);
    assert_eq!(res_h.scorer.kind, ScorerKind::Human);

    // WeightedThreshold below threshold
    let wt_low = CompositeScorer::new(
        "wt",
        "1",
        vec![s1, s2],
        CompositeMode::WeightedThreshold {
            weights: vec![1.0, 3.0],
            min_score: 0.8,
        },
    )
    .unwrap();
    let res_wt = wt_low.score(&case, &text_response("ok"));
    assert!(!res_wt.passed);
    assert!(res_wt.failure_reason.unwrap().contains("below threshold"));

    // Runtime ScorerKind propagation from child ScoreResult
    let dyn_comp = CompositeScorer::new(
        "dyn_comp",
        "1",
        vec![Arc::new(DynamicKindScorer)],
        CompositeMode::AllMustPass,
    )
    .unwrap();
    let res_dyn = dyn_comp.score(&case, &text_response("ok"));
    assert!(res_dyn.advisory_only);
    assert_eq!(res_dyn.scorer.kind, ScorerKind::ModelJudge);

    // ExpectationDispatchScorer rejects Custom expectation clearly
    let custom_case = base_case(
        "custom",
        EvalExpectation::Custom {
            payload: serde_json::json!({ "rule": "x" }),
        },
    );
    let custom_res = ExpectationDispatchScorer.score(&custom_case, &text_response("ok"));
    assert!(!custom_res.passed);
    assert!(custom_res
        .failure_reason
        .unwrap()
        .contains("custom EvalScorer"));
}
