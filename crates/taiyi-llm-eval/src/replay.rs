use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use taiyi_llm_core::LlmFailureKind;
use taiyi_llm_observe::{
    decode_events_jsonl, sanitize_event, ExecutionEvent, ExecutionEventKind, ExecutionOutcome,
};

use crate::{
    percentile_u64, wilson_95_interval, CaseScoreRecord, EvalError, EvalTargetReport,
    ScorerIdentity, ScorerKind,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReplayGroupBy {
    /// Groups by `tags["eval_target"]`, falling back to `final_route_id` or `"unknown"`.
    #[default]
    TargetTag,
    /// Groups by `final_route_id` (falling back to `"unknown"`).
    RouteId,
    /// Groups by `"{final_provider_id}/{final_model}"` (falling back to `"unknown"`).
    ProviderModel,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplayReport {
    pub groups: Vec<EvalTargetReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Deterministic offline analyzer that aggregates sanitized [`ExecutionEvent`] archives
/// and optional [`CaseScoreRecord`]s into comparable target/route metrics.
///
/// Note: `budget_stopped_cases` is always `0` during replay because skipped cases emit
/// no `ExecutionEvent`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ReplayAnalyzer;

impl ReplayAnalyzer {
    pub fn analyze_jsonl(
        jsonl: &str,
        scores: &[CaseScoreRecord],
        group_by: ReplayGroupBy,
    ) -> Result<ReplayReport, EvalError> {
        let events = decode_events_jsonl(jsonl)?;
        Ok(Self::analyze_events(&events, scores, group_by))
    }

    pub fn analyze_events(
        events: &[ExecutionEvent],
        scores: &[CaseScoreRecord],
        group_by: ReplayGroupBy,
    ) -> ReplayReport {
        let sanitized_events: Vec<ExecutionEvent> =
            events.iter().cloned().map(sanitize_event).collect();
        let mut by_exec: BTreeMap<&str, Vec<&ExecutionEvent>> = BTreeMap::new();
        let mut global_warnings = Vec::new();
        let mut empty_exec_id_seen = false;
        for event in &sanitized_events {
            if event.execution_id.trim().is_empty() {
                if !empty_exec_id_seen {
                    empty_exec_id_seen = true;
                    global_warnings
                        .push("encountered execution event with empty execution_id".to_string());
                }
                continue;
            }
            by_exec
                .entry(event.execution_id.as_str())
                .or_default()
                .push(event);
        }

        let mut scores_by_exec: BTreeMap<&str, Vec<&CaseScoreRecord>> = BTreeMap::new();
        for record in scores {
            scores_by_exec
                .entry(record.execution_id.as_str())
                .or_default()
                .push(record);
        }

        for exec_id in scores_by_exec.keys() {
            if !by_exec.contains_key(exec_id) {
                global_warnings.push(format!(
                    "score record references unknown execution_id '{exec_id}'"
                ));
            }
        }

        let mut accumulators: BTreeMap<String, GroupAccumulator> = BTreeMap::new();

        for (exec_id, exec_events) in by_exec {
            let mut started_count = 0usize;
            let mut completed_events: Vec<&ExecutionEvent> = Vec::new();
            for ev in &exec_events {
                match ev.kind {
                    ExecutionEventKind::ExecutionStarted { .. } => started_count += 1,
                    ExecutionEventKind::ExecutionCompleted { .. } => completed_events.push(ev),
                    _ => {}
                }
            }

            if completed_events.is_empty() {
                global_warnings.push(format!(
                    "execution '{exec_id}' is missing ExecutionCompleted (started={started_count})"
                ));
                if scores_by_exec.contains_key(exec_id) {
                    global_warnings.push(format!(
                        "score record for incomplete execution '{exec_id}' was skipped"
                    ));
                }
                continue;
            }
            if started_count == 0 {
                global_warnings.push(format!("execution '{exec_id}' is missing ExecutionStarted"));
            }
            if completed_events.len() > 1 {
                global_warnings.push(format!(
                    "execution '{exec_id}' contains {} ExecutionCompleted events; using highest (sequence, timestamp_unix_ms)",
                    completed_events.len()
                ));
            }
            let terminal = *completed_events
                .iter()
                .max_by_key(|ev| (ev.sequence, ev.timestamp_unix_ms))
                .expect("non-empty completed events");
            let group_key = resolve_group_key(terminal, group_by);
            let acc = accumulators.entry(group_key.clone()).or_default();
            acc.ingest_terminal(terminal);

            if let Some(records) = scores_by_exec.get(exec_id) {
                let mut seen_scorer_keys = BTreeSet::new();
                for record in records {
                    if group_by == ReplayGroupBy::TargetTag && record.target_id != group_key {
                        acc.warnings.push(format!(
                            "score record target_id '{}' mismatches resolved group '{group_key}' for execution '{exec_id}'",
                            record.target_id
                        ));
                    }
                    let dup_key = (
                        record.score.scorer.scorer_id.as_str(),
                        record.score.scorer.scorer_version.as_str(),
                    );
                    if !seen_scorer_keys.insert(dup_key) {
                        acc.warnings.push(format!(
                            "duplicate score record for execution '{exec_id}' and scorer '{}' v{}",
                            record.score.scorer.scorer_id, record.score.scorer.scorer_version
                        ));
                    }
                    acc.ingest_score(record);
                }
            }
        }

        let groups = accumulators
            .into_iter()
            .map(|(target_id, acc)| acc.finalize(target_id))
            .collect();

        ReplayReport {
            groups,
            warnings: global_warnings,
        }
    }
}

/// Aggregates a single target run's events & scores directly (ignoring tag eviction/mutation).
pub(crate) fn aggregate_single_target(
    target_id: &str,
    events: &[ExecutionEvent],
    scores: &[CaseScoreRecord],
) -> EvalTargetReport {
    let mut by_exec: BTreeMap<&str, Vec<&ExecutionEvent>> = BTreeMap::new();
    let mut warnings = Vec::new();
    for event in events {
        if event.execution_id.trim().is_empty() {
            warnings.push("encountered execution event with empty execution_id".to_string());
            continue;
        }
        by_exec
            .entry(event.execution_id.as_str())
            .or_default()
            .push(event);
    }

    let mut scores_by_exec: BTreeMap<&str, Vec<&CaseScoreRecord>> = BTreeMap::new();
    for record in scores {
        scores_by_exec
            .entry(record.execution_id.as_str())
            .or_default()
            .push(record);
    }

    let mut acc = GroupAccumulator::default();
    acc.warnings.extend(warnings);

    for exec_id in scores_by_exec.keys() {
        if !by_exec.contains_key(exec_id) {
            acc.warnings.push(format!(
                "score record references unknown execution_id '{exec_id}'"
            ));
        }
    }

    for (exec_id, exec_events) in by_exec {
        let mut started_count = 0usize;
        let mut completed_events: Vec<&ExecutionEvent> = Vec::new();
        for ev in &exec_events {
            match ev.kind {
                ExecutionEventKind::ExecutionStarted { .. } => started_count += 1,
                ExecutionEventKind::ExecutionCompleted { .. } => completed_events.push(ev),
                _ => {}
            }
        }
        if completed_events.is_empty() {
            acc.warnings.push(format!(
                "execution '{exec_id}' is missing ExecutionCompleted (started={started_count})"
            ));
            if scores_by_exec.contains_key(exec_id) {
                acc.warnings.push(format!(
                    "score record for incomplete execution '{exec_id}' was skipped"
                ));
            }
            continue;
        }
        if started_count == 0 {
            acc.warnings
                .push(format!("execution '{exec_id}' is missing ExecutionStarted"));
        }
        if completed_events.len() > 1 {
            acc.warnings.push(format!(
                "execution '{exec_id}' contains {} ExecutionCompleted events; using highest (sequence, timestamp_unix_ms)",
                completed_events.len()
            ));
        }
        let terminal = *completed_events
            .iter()
            .max_by_key(|ev| (ev.sequence, ev.timestamp_unix_ms))
            .expect("non-empty completed events");
        acc.ingest_terminal(terminal);
        if let Some(records) = scores_by_exec.get(exec_id) {
            for record in records {
                acc.ingest_score(record);
            }
        }
    }

    acc.finalize(target_id.to_string())
}

fn resolve_group_key(event: &ExecutionEvent, group_by: ReplayGroupBy) -> String {
    let (final_route_id, final_provider_id, final_model) = match &event.kind {
        ExecutionEventKind::ExecutionCompleted {
            final_route_id,
            final_provider_id,
            final_model,
            ..
        } => (
            final_route_id.as_deref(),
            final_provider_id.as_deref(),
            final_model.as_deref(),
        ),
        _ => (None, None, None),
    };

    match group_by {
        ReplayGroupBy::TargetTag => event
            .tags
            .get("eval_target")
            .cloned()
            .or_else(|| final_route_id.map(str::to_string))
            .unwrap_or_else(|| "unknown".to_string()),
        ReplayGroupBy::RouteId => final_route_id
            .map(str::to_string)
            .unwrap_or_else(|| "unknown".to_string()),
        ReplayGroupBy::ProviderModel => match (final_provider_id, final_model) {
            (Some(p), Some(m)) => format!("{p}/{m}"),
            (Some(p), None) => p.to_string(),
            _ => "unknown".to_string(),
        },
    }
}

#[derive(Default)]
struct GroupAccumulator {
    sample_size: usize,
    scored_count: usize,
    passed_count: usize,
    score_sum: f64,
    advisory_only: bool,
    scorers: BTreeSet<(String, String, String)>,
    scorer_identities: Vec<ScorerIdentity>,
    succeeded_count: usize,
    failed_count: usize,
    cancelled_count: usize,
    deadline_exceeded_count: usize,
    admission_rejected_count: usize,
    failure_breakdown: BTreeMap<String, usize>,
    latencies: Vec<u64>,
    ttfts: Vec<u64>,
    total_input_tokens: u64,
    total_output_tokens: u64,
    total_cached_input_tokens: u64,
    total_reasoning_tokens: u64,
    total_advisory_cost_microunits: u64,
    cost_samples: u64,
    cost_currency: Option<String>,
    mixed_currency: bool,
    warnings: Vec<String>,
}

impl GroupAccumulator {
    fn ingest_terminal(&mut self, event: &ExecutionEvent) {
        let ExecutionEventKind::ExecutionCompleted {
            outcome,
            total_latency_ms,
            ttft_ms,
            usage,
            advisory_cost,
            failure_kind,
            ..
        } = &event.kind
        else {
            return;
        };

        self.sample_size += 1;
        self.latencies.push(*total_latency_ms);
        if let Some(ttft) = ttft_ms {
            self.ttfts.push(*ttft);
        }

        match outcome {
            ExecutionOutcome::Succeeded => self.succeeded_count += 1,
            ExecutionOutcome::Failed => self.failed_count += 1,
            ExecutionOutcome::Cancelled => self.cancelled_count += 1,
            ExecutionOutcome::DeadlineExceeded => self.deadline_exceeded_count += 1,
            ExecutionOutcome::AdmissionRejected => self.admission_rejected_count += 1,
        }
        if let Some(kind) = failure_kind {
            *self
                .failure_breakdown
                .entry(failure_kind_label(kind).to_string())
                .or_insert(0) += 1;
        }
        if let Some(usage) = usage {
            self.total_input_tokens = self
                .total_input_tokens
                .saturating_add(u64::from(usage.input_tokens.unwrap_or(0)));
            self.total_output_tokens = self
                .total_output_tokens
                .saturating_add(u64::from(usage.output_tokens.unwrap_or(0)));
            self.total_cached_input_tokens = self
                .total_cached_input_tokens
                .saturating_add(u64::from(usage.cached_input_tokens.unwrap_or(0)));
            self.total_reasoning_tokens = self
                .total_reasoning_tokens
                .saturating_add(u64::from(usage.reasoning_tokens.unwrap_or(0)));
        }
        if let Some(cost) = advisory_cost {
            let normalized_currency = cost.currency.trim().to_ascii_uppercase();
            if let Some(existing) = &self.cost_currency {
                if existing != &normalized_currency && !self.mixed_currency {
                    self.mixed_currency = true;
                    self.warnings.push(format!(
                        "mixed advisory cost currencies encountered ('{existing}' vs '{normalized_currency}')"
                    ));
                }
            } else {
                self.cost_currency = Some(normalized_currency);
            }
            self.total_advisory_cost_microunits = self
                .total_advisory_cost_microunits
                .saturating_add(cost.total_cost_microunits);
            self.cost_samples += 1;
        }
    }

    fn ingest_score(&mut self, record: &CaseScoreRecord) {
        self.scored_count += 1;
        let is_finite = record.score.score.is_finite();
        if !is_finite {
            self.warnings.push(format!(
                "non-finite score encountered for execution '{}'; treated as failed (0.0)",
                record.execution_id
            ));
        }
        if is_finite && record.score.passed {
            self.passed_count += 1;
        }
        let s = if is_finite {
            record.score.score.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.score_sum += s;
        // Never trust deserialized advisory_only alone for non-deterministic scorer kinds.
        if record.score.advisory_only || record.score.scorer.kind != ScorerKind::Deterministic {
            self.advisory_only = true;
        }
        let key = (
            record.score.scorer.scorer_id.clone(),
            record.score.scorer.scorer_version.clone(),
            format!("{:?}", record.score.scorer.kind),
        );
        if self.scorers.insert(key) {
            self.scorer_identities.push(record.score.scorer.clone());
        }
    }

    fn finalize(self, target_id: String) -> EvalTargetReport {
        let denom = self.scored_count;
        let pass_rate = if denom == 0 {
            0.0
        } else {
            (self.passed_count as f64) / (denom as f64)
        };
        let mean_score = if denom == 0 {
            0.0
        } else {
            self.score_sum / (denom as f64)
        };
        let (total_cost, mean_cost, currency) = if self.mixed_currency {
            (0, None, None)
        } else {
            (
                self.total_advisory_cost_microunits,
                (self.cost_samples > 0)
                    .then(|| self.total_advisory_cost_microunits / self.cost_samples),
                self.cost_currency,
            )
        };

        EvalTargetReport {
            target_id,
            sample_size: self.sample_size,
            scored_count: self.scored_count,
            passed_count: self.passed_count,
            pass_rate,
            pass_rate_ci95: wilson_95_interval(self.passed_count, denom),
            mean_score,
            advisory_only: self.advisory_only,
            scorers: self.scorer_identities,
            succeeded_count: self.succeeded_count,
            failed_count: self.failed_count,
            cancelled_count: self.cancelled_count,
            deadline_exceeded_count: self.deadline_exceeded_count,
            admission_rejected_count: self.admission_rejected_count,
            failure_breakdown: self.failure_breakdown,
            latency_p50_ms: percentile_u64(&self.latencies, 50.0),
            latency_p95_ms: percentile_u64(&self.latencies, 95.0),
            ttft_p50_ms: percentile_u64(&self.ttfts, 50.0),
            ttft_p95_ms: percentile_u64(&self.ttfts, 95.0),
            total_input_tokens: self.total_input_tokens,
            total_output_tokens: self.total_output_tokens,
            total_cached_input_tokens: self.total_cached_input_tokens,
            total_reasoning_tokens: self.total_reasoning_tokens,
            total_advisory_cost_microunits: total_cost,
            mean_advisory_cost_microunits: mean_cost,
            cost_currency: currency,
            budget_stopped_cases: 0,
            warnings: self.warnings,
        }
    }
}

fn failure_kind_label(kind: &LlmFailureKind) -> &'static str {
    match kind {
        LlmFailureKind::AuthMissing => "auth_missing",
        LlmFailureKind::AuthRejected => "auth_rejected",
        LlmFailureKind::RateLimited { .. } => "rate_limited",
        LlmFailureKind::ContextOverflow => "context_overflow",
        LlmFailureKind::Transient => "transient",
        LlmFailureKind::ProviderOverloaded => "provider_overloaded",
        LlmFailureKind::QuotaExceeded => "quota_exceeded",
        LlmFailureKind::SchemaMismatch => "schema_mismatch",
        LlmFailureKind::InvalidRequest => "invalid_request",
        LlmFailureKind::UnsupportedFeature => "unsupported_feature",
        LlmFailureKind::NonRetryable => "non_retryable",
    }
}
