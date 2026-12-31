use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{EvalError, ScoreResult, ScorerIdentity, TaskClass};

const WILSON_Z_95: f64 = 1.959_963_984_540_054;

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct WilsonInterval {
    pub low: f64,
    pub high: f64,
}

/// Computes the 95% Wilson score confidence interval for a binomial proportion.
/// Returns `[0.0, 0.0]` when `total == 0` (never produces NaN).
pub fn wilson_95_interval(passed: usize, total: usize) -> WilsonInterval {
    if total == 0 {
        return WilsonInterval {
            low: 0.0,
            high: 0.0,
        };
    }
    let clamped_passed = passed.min(total);
    let n = total as f64;
    let p = (clamped_passed as f64) / n;
    let z2 = WILSON_Z_95 * WILSON_Z_95;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let variance_term = ((p * (1.0 - p) + z2 / (4.0 * n)) / n).max(0.0);
    let half = (WILSON_Z_95 * variance_term.sqrt()) / denom;
    let low = if clamped_passed == 0 {
        0.0
    } else {
        (center - half).clamp(0.0, 1.0)
    };
    let high = if clamped_passed == total {
        1.0
    } else {
        (center + half).clamp(0.0, 1.0)
    };
    WilsonInterval { low, high }
}

/// Computes the nearest-rank percentile (`pct` in `0.0..=100.0`) over a slice of `u64` values.
/// Returns `None` if `values` is empty or `pct` is non-finite or outside `0.0..=100.0`.
pub fn percentile_u64(values: &[u64], pct: f64) -> Option<u64> {
    if values.is_empty() || !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    if pct == 0.0 {
        return Some(sorted[0]);
    }
    // Multiply before dividing by 100.0 to avoid IEEE-754 drift such as (14.0/100.0)*100.0 = 14.000000000000002.
    let rank = ((pct * (sorted.len() as f64)) / 100.0).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    Some(sorted[idx])
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseScoreRecord {
    pub execution_id: String,
    pub case_id: String,
    pub target_id: String,
    pub score: ScoreResult,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalTargetReport {
    pub target_id: String,
    pub sample_size: usize,
    pub scored_count: usize,
    pub passed_count: usize,
    pub pass_rate: f64,
    pub pass_rate_ci95: WilsonInterval,
    pub mean_score: f64,
    pub advisory_only: bool,
    #[serde(default)]
    pub scorers: Vec<ScorerIdentity>,
    pub succeeded_count: usize,
    pub failed_count: usize,
    pub cancelled_count: usize,
    pub deadline_exceeded_count: usize,
    pub admission_rejected_count: usize,
    #[serde(default)]
    pub failure_breakdown: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_p50_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_p95_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_p50_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_p95_ms: Option<u64>,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cached_input_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub total_advisory_cost_microunits: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_advisory_cost_microunits: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_currency: Option<String>,
    /// Populated by `EvalRunner` when `max_advisory_cost_microunits` stops remaining cases.
    /// Always `0` in `ReplayAnalyzer` because skipped cases emit no `ExecutionEvent`.
    #[serde(default)]
    pub budget_stopped_cases: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkComparison {
    pub dataset_id: String,
    pub dataset_version: String,
    pub task_class: TaskClass,
    pub targets: Vec<EvalTargetReport>,
}

impl BenchmarkComparison {
    pub fn to_json_pretty(&self) -> Result<String, EvalError> {
        serde_json::to_string_pretty(self).map_err(|err| EvalError::Codec {
            message: format!(
                "failed to serialize benchmark comparison: {:?}",
                err.classify()
            ),
        })
    }

    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let safe_dataset = escape_md_cell(&self.dataset_id);
        let safe_version = escape_md_cell(&self.dataset_version);
        out.push_str(&format!(
            "# Benchmark Comparison: `{safe_dataset}` (`{safe_version}`)\n\n"
        ));
        out.push_str("| Target | n | Pass Rate (95% CI) | Mean Score | Latency p50/p95 (ms) | TTFT p50/p95 (ms) | Advisory Cost (total / mean) | Failures |\n");
        out.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        let mut any_advisory = false;
        for target in &self.targets {
            let pass_pct = target.pass_rate * 100.0;
            let ci_low = target.pass_rate_ci95.low * 100.0;
            let ci_high = target.pass_rate_ci95.high * 100.0;
            let lat = format_pair(target.latency_p50_ms, target.latency_p95_ms);
            let ttft = format_pair(target.ttft_p50_ms, target.ttft_p95_ms);
            let currency = target.cost_currency.as_deref().unwrap_or("-");
            let mean_cost = target
                .mean_advisory_cost_microunits
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string());
            let cost = format!(
                "{} / {} {}",
                target.total_advisory_cost_microunits, mean_cost, currency
            );
            let failures = target.failed_count
                + target.cancelled_count
                + target.deadline_exceeded_count
                + target.admission_rejected_count;
            let advisory_mark = if target.advisory_only {
                any_advisory = true;
                " *"
            } else {
                ""
            };
            let safe_target = escape_md_cell(&target.target_id);
            out.push_str(&format!(
                "| {safe_target}{advisory_mark} | {} | {:.1}% [{:.1}%, {:.1}%] | {:.3} | {} | {} | {} | {} |\n",
                target.sample_size,
                pass_pct,
                ci_low,
                ci_high,
                target.mean_score,
                lat,
                ttft,
                cost,
                failures
            ));
        }
        if any_advisory {
            out.push_str("\n`*` Advisory-only score (includes human or model-judge scorer).\n");
        }
        out
    }
}

fn escape_md_cell(value: &str) -> String {
    value.replace('|', "\\|").replace(['\r', '\n'], " ")
}

fn format_pair(p50: Option<u64>, p95: Option<u64>) -> String {
    match (p50, p95) {
        (Some(a), Some(b)) => format!("{a} / {b}"),
        _ => "-".to_string(),
    }
}
