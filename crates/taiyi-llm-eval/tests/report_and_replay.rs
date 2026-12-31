use std::collections::BTreeMap;

use taiyi_llm_core::{LlmFailureKind, LlmUsage};
use taiyi_llm_eval::{
    percentile_u64, wilson_95_interval, BenchmarkComparison, CaseScoreRecord, ReplayAnalyzer,
    ReplayGroupBy, ScoreResult, ScorerIdentity, ScorerKind, TaskClass,
};
use taiyi_llm_observe::{
    AdvisoryCostSummary, ExecutionEvent, ExecutionEventKind, ExecutionOutcome,
};

struct EventSpec<'a> {
    exec_id: &'a str,
    seq: u64,
    target: &'a str,
    route_id: &'a str,
    provider_id: &'a str,
    model: &'a str,
    outcome: ExecutionOutcome,
    latency_ms: u64,
    ttft_ms: Option<u64>,
    cost_microunits: Option<u64>,
    currency: &'a str,
    failure_kind: Option<LlmFailureKind>,
}

fn completed_event(spec: EventSpec<'_>) -> ExecutionEvent {
    let mut tags = BTreeMap::new();
    tags.insert("eval_target".to_string(), spec.target.to_string());
    let mut ev = ExecutionEvent::new(
        spec.seq,
        1_700_000_000_000 + spec.seq,
        spec.exec_id,
        ExecutionEventKind::ExecutionCompleted {
            outcome: spec.outcome,
            total_latency_ms: spec.latency_ms,
            ttft_ms: spec.ttft_ms,
            total_attempts: 1,
            final_route_id: Some(spec.route_id.to_string()),
            final_provider_id: Some(spec.provider_id.to_string()),
            final_model: Some(spec.model.to_string()),
            finish_reason: None,
            usage: Some(LlmUsage {
                input_tokens: Some(100),
                output_tokens: Some(50),
                total_tokens: Some(150),
                cached_input_tokens: Some(25),
                reasoning_tokens: Some(10),
                ..Default::default()
            }),
            advisory_cost: spec.cost_microunits.map(|total| AdvisoryCostSummary {
                total_cost_microunits: total,
                currency: spec.currency.to_string(),
                effective_date: "2026-12-31".to_string(),
                ..Default::default()
            }),
            failure_kind: spec.failure_kind,
        },
    );
    ev.tags = tags;
    ev
}

#[test]
fn wilson_interval_and_percentiles_handle_all_boundary_cases() {
    let empty = wilson_95_interval(0, 0);
    assert_eq!(empty.low, 0.0);
    assert_eq!(empty.high, 0.0);

    let none_passed = wilson_95_interval(0, 10);
    assert_eq!(none_passed.low, 0.0);
    assert!(none_passed.high > 0.25 && none_passed.high < 0.35);

    let all_passed = wilson_95_interval(10, 10);
    assert!(all_passed.low > 0.65 && all_passed.low < 0.75);
    assert_eq!(all_passed.high, 1.0);

    let half = wilson_95_interval(5, 10);
    assert!(half.low < 0.5 && half.high > 0.5);
    assert!(half.low.is_finite() && half.high.is_finite());

    // Clamped when passed > total
    let clamped = wilson_95_interval(20, 10);
    assert_eq!(clamped, all_passed);

    // Percentiles
    assert_eq!(percentile_u64(&[], 50.0), None);
    assert_eq!(percentile_u64(&[42], 50.0), Some(42));
    assert_eq!(percentile_u64(&[42], 95.0), Some(42));
    assert_eq!(percentile_u64(&[42], f64::NAN), None);
    let vals: Vec<u64> = (1..=20).collect();
    assert_eq!(percentile_u64(&vals, 50.0), Some(10));
    assert_eq!(percentile_u64(&vals, 95.0), Some(19));
    assert_eq!(percentile_u64(&vals, 0.0), Some(1));
}

#[test]
fn replay_analyzer_groups_correctly_and_emits_explicit_anomaly_warnings() {
    let events = vec![
        // Incomplete execution (missing ExecutionCompleted)
        ExecutionEvent::new(
            1,
            100,
            "exec-incomplete",
            ExecutionEventKind::ExecutionStarted {
                streaming: false,
                route_count: 1,
                max_attempts_per_route: 1,
            },
        ),
        // Duplicate ExecutionCompleted for exec-1 (uses last: latency 200)
        completed_event(EventSpec {
            exec_id: "exec-1",
            seq: 1,
            target: "alpha",
            route_id: "route-a",
            provider_id: "openai",
            model: "gpt-4o-mini",
            outcome: ExecutionOutcome::Succeeded,
            latency_ms: 100,
            ttft_ms: Some(30),
            cost_microunits: Some(10),
            currency: "USD",
            failure_kind: None,
        }),
        completed_event(EventSpec {
            exec_id: "exec-1",
            seq: 2,
            target: "alpha",
            route_id: "route-a",
            provider_id: "openai",
            model: "gpt-4o-mini",
            outcome: ExecutionOutcome::Succeeded,
            latency_ms: 200,
            ttft_ms: Some(40),
            cost_microunits: Some(10),
            currency: "USD",
            failure_kind: None,
        }),
        // Mixed currency within same group alpha
        completed_event(EventSpec {
            exec_id: "exec-2",
            seq: 1,
            target: "alpha",
            route_id: "route-b",
            provider_id: "anthropic",
            model: "claude-3-5-sonnet",
            outcome: ExecutionOutcome::Failed,
            latency_ms: 400,
            ttft_ms: Some(80),
            cost_microunits: Some(20),
            currency: "EUR",
            failure_kind: Some(LlmFailureKind::Transient),
        }),
    ];

    let scores = vec![
        CaseScoreRecord {
            execution_id: "exec-1".to_string(),
            case_id: "c1".to_string(),
            target_id: "alpha".to_string(),
            score: ScoreResult::new(
                ScorerIdentity {
                    scorer_id: "det".to_string(),
                    scorer_version: "1".to_string(),
                    kind: ScorerKind::Deterministic,
                },
                true,
                1.0,
                None,
            ),
        },
        CaseScoreRecord {
            execution_id: "exec-unknown".to_string(),
            case_id: "c2".to_string(),
            target_id: "alpha".to_string(),
            score: ScoreResult::new(
                ScorerIdentity {
                    scorer_id: "det".to_string(),
                    scorer_version: "1".to_string(),
                    kind: ScorerKind::Deterministic,
                },
                false,
                0.0,
                Some("missing".to_string()),
            ),
        },
    ];

    let by_target = ReplayAnalyzer::analyze_events(&events, &scores, ReplayGroupBy::TargetTag);
    assert!(by_target
        .warnings
        .iter()
        .any(|w| w.contains("exec-incomplete") && w.contains("missing ExecutionCompleted")));
    assert!(by_target
        .warnings
        .iter()
        .any(|w| w.contains("exec-1") && w.contains("2 ExecutionCompleted")));
    assert!(by_target
        .warnings
        .iter()
        .any(|w| w.contains("exec-unknown")));

    assert_eq!(by_target.groups.len(), 1);
    let alpha = &by_target.groups[0];
    assert_eq!(alpha.target_id, "alpha");
    assert_eq!(alpha.sample_size, 2);
    assert_eq!(alpha.scored_count, 1);
    assert_eq!(alpha.passed_count, 1);
    assert_eq!(alpha.succeeded_count, 1);
    assert_eq!(alpha.failed_count, 1);
    assert_eq!(alpha.failure_breakdown.get("transient"), Some(&1));
    assert_eq!(alpha.latency_p50_ms, Some(200));
    assert_eq!(alpha.latency_p95_ms, Some(400));
    assert_eq!(alpha.ttft_p50_ms, Some(40));
    assert_eq!(alpha.cost_currency, None);
    assert_eq!(alpha.mean_advisory_cost_microunits, None);
    assert!(alpha
        .warnings
        .iter()
        .any(|w| w.contains("mixed advisory cost currencies")));

    let by_route = ReplayAnalyzer::analyze_events(&events, &[], ReplayGroupBy::RouteId);
    let route_ids: Vec<&str> = by_route
        .groups
        .iter()
        .map(|g| g.target_id.as_str())
        .collect();
    assert_eq!(route_ids, vec!["route-a", "route-b"]);

    let by_model = ReplayAnalyzer::analyze_events(&events, &[], ReplayGroupBy::ProviderModel);
    let model_ids: Vec<&str> = by_model
        .groups
        .iter()
        .map(|g| g.target_id.as_str())
        .collect();
    assert_eq!(
        model_ids,
        vec!["anthropic/claude-3-5-sonnet", "openai/gpt-4o-mini"]
    );

    let comparison = BenchmarkComparison {
        dataset_id: "replay-ds".to_string(),
        dataset_version: "1.0.0".to_string(),
        task_class: TaskClass::JsonDecision,
        targets: by_target.groups,
    };
    let json = comparison.to_json_pretty().unwrap();
    assert!(json.contains("replay-ds"));
    let md = comparison.to_markdown();
    assert!(md.contains("| Target | n | Pass Rate (95% CI) |"));
    assert!(md.contains("| alpha | 2 | 100.0%"));
}

#[test]
fn replay_analyzer_handles_jsonl_errors_anomalies_out_of_order_duplicates_and_currency_rules() {
    // JSONL error paths
    assert!(ReplayAnalyzer::analyze_jsonl("{bad", &[], ReplayGroupBy::TargetTag).is_err());
    let oversized = "x".repeat(taiyi_llm_observe::MAX_JSONL_BYTES + 1);
    assert!(ReplayAnalyzer::analyze_jsonl(&oversized, &[], ReplayGroupBy::TargetTag).is_err());
    let wrong_schema = r#"{"schema_version":99,"sequence":1,"timestamp_unix_ms":1,"execution_id":"e1","kind":{"type":"execution_started","streaming":false,"route_count":1,"max_attempts_per_route":1}}"#;
    assert!(ReplayAnalyzer::analyze_jsonl(wrong_schema, &[], ReplayGroupBy::TargetTag).is_err());

    // Empty events & scores
    let empty = ReplayAnalyzer::analyze_events(&[], &[], ReplayGroupBy::TargetTag);
    assert!(empty.groups.is_empty());
    assert!(empty.warnings.is_empty());

    // Empty execution_id, missing ExecutionStarted, out-of-order duplicate ExecutionCompleted (seq=2 before seq=1),
    // and incomplete execution referenced by a score record.
    let events = vec![
        ExecutionEvent::new(
            1,
            10,
            "   ",
            ExecutionEventKind::ExecutionStarted {
                streaming: false,
                route_count: 1,
                max_attempts_per_route: 1,
            },
        ),
        completed_event(EventSpec {
            exec_id: "ooo",
            seq: 2,
            target: "t",
            route_id: "r1",
            provider_id: "openai",
            model: "m1",
            outcome: ExecutionOutcome::Succeeded,
            latency_ms: 250,
            ttft_ms: None,
            cost_microunits: Some(10),
            currency: "usd",
            failure_kind: None,
        }),
        completed_event(EventSpec {
            exec_id: "ooo",
            seq: 1,
            target: "t",
            route_id: "r1",
            provider_id: "openai",
            model: "m1",
            outcome: ExecutionOutcome::Succeeded,
            latency_ms: 99,
            ttft_ms: None,
            cost_microunits: Some(10),
            currency: "USD",
            failure_kind: None,
        }),
        completed_event(EventSpec {
            exec_id: "same-curr",
            seq: 1,
            target: "t",
            route_id: "r1",
            provider_id: "openai",
            model: "m1",
            outcome: ExecutionOutcome::Succeeded,
            latency_ms: 300,
            ttft_ms: None,
            cost_microunits: Some(20),
            currency: "USD",
            failure_kind: None,
        }),
        ExecutionEvent::new(
            1,
            20,
            "incomplete",
            ExecutionEventKind::ExecutionStarted {
                streaming: false,
                route_count: 1,
                max_attempts_per_route: 1,
            },
        ),
    ];

    // Deserialized ModelJudge score omitting advisory_only must still force advisory_only=true
    let judge_record: CaseScoreRecord = serde_json::from_str(
        r#"{
            "execution_id": "ooo",
            "case_id": "c1",
            "target_id": "wrong-target",
            "score": {
                "scorer": { "scorer_id": "j", "scorer_version": "1", "kind": "model_judge" },
                "passed": true,
                "score": 0.9
            }
        }"#,
    )
    .unwrap();
    let human_record: CaseScoreRecord = serde_json::from_str(
        r#"{
            "execution_id": "ooo",
            "case_id": "c1",
            "target_id": "t",
            "score": {
                "scorer": { "scorer_id": "j", "scorer_version": "1", "kind": "human" },
                "passed": true,
                "score": 0.8
            }
        }"#,
    )
    .unwrap();
    let nan_record = CaseScoreRecord {
        execution_id: "same-curr".to_string(),
        case_id: "c2".to_string(),
        target_id: "t".to_string(),
        score: ScoreResult {
            scorer: ScorerIdentity {
                scorer_id: "det".to_string(),
                scorer_version: "1".to_string(),
                kind: ScorerKind::Deterministic,
            },
            passed: true,
            score: f64::NAN,
            failure_reason: None,
            advisory_only: false,
        },
    };
    let incomplete_score = CaseScoreRecord {
        execution_id: "incomplete".to_string(),
        case_id: "c3".to_string(),
        target_id: "t".to_string(),
        score: ScoreResult::new(
            ScorerIdentity {
                scorer_id: "det".to_string(),
                scorer_version: "1".to_string(),
                kind: ScorerKind::Deterministic,
            },
            true,
            1.0,
            None,
        ),
    };

    let rep = ReplayAnalyzer::analyze_events(
        &events,
        &[judge_record, human_record, nan_record, incomplete_score],
        ReplayGroupBy::TargetTag,
    );
    assert!(rep
        .warnings
        .iter()
        .any(|w| w.contains("empty execution_id")));
    assert!(rep
        .warnings
        .iter()
        .any(|w| w.contains("ooo") && w.contains("missing ExecutionStarted")));
    assert!(rep
        .warnings
        .iter()
        .any(|w| w.contains("incomplete") && w.contains("skipped")));

    let g = &rep.groups[0];
    // Out-of-order duplicate picked seq=2 (latency 250ms), not seq=1 (99ms)
    assert_eq!(g.latency_p50_ms, Some(250));
    // "usd" and "USD" normalized as same currency
    assert_eq!(g.cost_currency.as_deref(), Some("USD"));
    assert_eq!(g.total_advisory_cost_microunits, 30);
    assert_eq!(g.mean_advisory_cost_microunits, Some(15));
    // Advisory forced even when JSON omitted advisory_only
    assert!(g.advisory_only);
    // NaN deserialized score did NOT increment passed_count (only judge + human passed)
    assert_eq!(g.scored_count, 3);
    assert_eq!(g.passed_count, 2);
    assert!(g
        .warnings
        .iter()
        .any(|w| w.contains("mismatches resolved group")));
    assert!(g
        .warnings
        .iter()
        .any(|w| w.contains("duplicate score record")));
    assert!(g.warnings.iter().any(|w| w.contains("non-finite score")));

    // Mixed currency zeroes total_advisory_cost_microunits, clears mean & currency
    let mixed_events = vec![
        completed_event(EventSpec {
            exec_id: "m1",
            seq: 1,
            target: "mix",
            route_id: "r1",
            provider_id: "p",
            model: "m",
            outcome: ExecutionOutcome::Succeeded,
            latency_ms: 10,
            ttft_ms: None,
            cost_microunits: Some(50),
            currency: "USD",
            failure_kind: None,
        }),
        completed_event(EventSpec {
            exec_id: "m2",
            seq: 1,
            target: "mix",
            route_id: "r1",
            provider_id: "p",
            model: "m",
            outcome: ExecutionOutcome::Succeeded,
            latency_ms: 20,
            ttft_ms: None,
            cost_microunits: Some(70),
            currency: "EUR",
            failure_kind: None,
        }),
    ];
    let mixed = ReplayAnalyzer::analyze_events(&mixed_events, &[], ReplayGroupBy::TargetTag);
    assert_eq!(mixed.groups[0].total_advisory_cost_microunits, 0);
    assert_eq!(mixed.groups[0].mean_advisory_cost_microunits, None);
    assert_eq!(mixed.groups[0].cost_currency, None);
}

#[test]
fn percentile_precision_wilson_large_n_and_markdown_escaping_and_advisory_footnote() {
    // IEEE-754 multiply-before-divide regression: (14.0/100.0)*100.0 == 14.000000000000002
    let hundred: Vec<u64> = (1..=100).collect();
    assert_eq!(percentile_u64(&hundred, 14.0), Some(14));
    assert_eq!(percentile_u64(&hundred, -1.0), None);
    assert_eq!(percentile_u64(&hundred, 100.1), None);
    assert_eq!(percentile_u64(&hundred, f64::INFINITY), None);
    assert_eq!(percentile_u64(&hundred, f64::NEG_INFINITY), None);

    // Large n Wilson 95% CI stays finite and tightly centered around 0.5
    let large = wilson_95_interval(500_000, 1_000_000);
    assert!(large.low.is_finite() && large.high.is_finite());
    assert!(large.low > 0.498 && large.low < 0.5);
    assert!(large.high > 0.5 && large.high < 0.502);

    // Markdown escaping for '|', '\n', '\r' + advisory-only footnote
    let mut group = ReplayAnalyzer::analyze_events(&[], &[], ReplayGroupBy::TargetTag).groups;
    let rep = taiyi_llm_eval::EvalTargetReport {
        target_id: "a|b\nc\rd".to_string(),
        sample_size: 1,
        scored_count: 1,
        passed_count: 1,
        pass_rate: 1.0,
        pass_rate_ci95: wilson_95_interval(1, 1),
        mean_score: 1.0,
        advisory_only: true,
        ..Default::default()
    };
    group.push(rep);
    let md = BenchmarkComparison {
        dataset_id: "ds|1\n".to_string(),
        dataset_version: "1.0|rc".to_string(),
        task_class: TaskClass::JsonDecision,
        targets: group,
    }
    .to_markdown();
    assert!(md.contains("`ds\\|1 `"));
    assert!(md.contains("`1.0\\|rc`"));
    assert!(md.contains("| a\\|b c d * |"));
    assert!(md.contains("Advisory-only score"));
}
