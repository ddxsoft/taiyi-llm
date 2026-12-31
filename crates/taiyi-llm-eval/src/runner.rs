use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use futures_util::StreamExt;
use taiyi_llm_core::{
    LlmAssistantMessage, LlmContentBlock, LlmDriver, LlmError, LlmFailureKind, LlmFinishReason,
    LlmResponse, LlmStreamEvent, LlmToolCall, LlmUsage,
};
use taiyi_llm_observe::{
    generate_execution_id, redact_secrets_text, AdvisoryCostEstimator, ExecutionEvent,
    ExecutionEventKind, ExecutionEventSink, ExecutionPolicyMetadata, ObserveError,
    RecordingExecutionEventSink, MAX_EVENT_TAGS, MAX_TAG_VALUE_CHARS,
};
use taiyi_llm_reliable::{LlmDriverFactory, LlmFallbackPolicy, LlmRoute, ReliableLlmDriverBuilder};
use tokio::sync::Semaphore;

use crate::{
    replay::aggregate_single_target, validate_dataset, BenchmarkComparison, CaseScoreRecord,
    EvalDataset, EvalError, EvalScorer, ScoreResult,
};

pub const MAX_EVAL_CONCURRENCY: usize = 64;
const MAX_STREAM_BUFFER_BYTES: usize = 4 * 1024 * 1024;
const RESERVED_EVAL_TAG_COUNT: usize = 3; // eval_target, eval_case, eval_dataset

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EvalExecutionMode {
    #[default]
    Complete,
    Stream,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalRunConfig {
    pub mode: EvalExecutionMode,
    pub max_concurrency: usize,
    pub max_cases: Option<usize>,
    /// Advisory cost budget per target in microunits. Once reached/exceeded, remaining cases
    /// for that target are skipped. Use `max_concurrency = 1` for strict per-case cutoff.
    pub max_advisory_cost_microunits: Option<u64>,
}

impl Default for EvalRunConfig {
    fn default() -> Self {
        Self {
            mode: EvalExecutionMode::Complete,
            max_concurrency: 4,
            max_cases: None,
            max_advisory_cost_microunits: None,
        }
    }
}

impl EvalRunConfig {
    pub fn validate(&self) -> Result<(), EvalError> {
        if !(1..=MAX_EVAL_CONCURRENCY).contains(&self.max_concurrency) {
            return Err(EvalError::InvalidConfig {
                message: format!(
                    "max_concurrency {} must be in 1..={MAX_EVAL_CONCURRENCY}",
                    self.max_concurrency
                ),
            });
        }
        if self.max_cases == Some(0) {
            return Err(EvalError::InvalidConfig {
                message: "max_cases must be >= 1 when set".to_string(),
            });
        }
        Ok(())
    }
}

pub struct EvalTarget {
    pub target_id: String,
    pub provider_id: String,
    pub model: String,
    pub driver: Arc<dyn LlmDriver>,
    pub cost_estimator: Option<Arc<dyn AdvisoryCostEstimator>>,
    pub policy_metadata: Option<ExecutionPolicyMetadata>,
    /// Optional recorder already attached to `driver` (e.g. a multi-route `ReliableLlmDriver`).
    /// Must NOT be combined with `cost_estimator` or `policy_metadata` on the same `EvalTarget`.
    pub observer_recorder: Option<Arc<RecordingExecutionEventSink>>,
}

impl EvalTarget {
    pub fn new(
        target_id: impl Into<String>,
        provider_id: impl Into<String>,
        model: impl Into<String>,
        driver: Arc<dyn LlmDriver>,
    ) -> Self {
        Self {
            target_id: target_id.into(),
            provider_id: provider_id.into(),
            model: model.into(),
            driver,
            cost_estimator: None,
            policy_metadata: None,
            observer_recorder: None,
        }
    }

    pub fn with_cost_estimator(mut self, estimator: Arc<dyn AdvisoryCostEstimator>) -> Self {
        self.cost_estimator = Some(estimator);
        self
    }

    pub fn with_policy_metadata(mut self, metadata: ExecutionPolicyMetadata) -> Self {
        self.policy_metadata = Some(metadata);
        self
    }

    pub fn with_observer_recorder(mut self, recorder: Arc<RecordingExecutionEventSink>) -> Self {
        self.observer_recorder = Some(recorder);
        self
    }
}

#[derive(Debug, Clone)]
pub struct EvalRunOutput {
    pub comparison: BenchmarkComparison,
    pub events: Vec<ExecutionEvent>,
    pub scores: Vec<CaseScoreRecord>,
}

#[derive(Clone)]
struct SingleDriverFactory {
    driver: Arc<dyn LlmDriver>,
}

#[async_trait::async_trait]
impl LlmDriverFactory for SingleDriverFactory {
    async fn build_driver(&self, _route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError> {
        Ok(Arc::clone(&self.driver))
    }
}

/// Forwards events to the internal recorder while updating cumulative advisory cost in O(1)
/// with saturating arithmetic.
struct CostTrackingSink {
    inner: Arc<RecordingExecutionEventSink>,
    spent_cost: Arc<AtomicU64>,
}

impl ExecutionEventSink for CostTrackingSink {
    fn emit(&self, event: ExecutionEvent) -> Result<(), ObserveError> {
        if let ExecutionEventKind::ExecutionCompleted {
            advisory_cost: Some(ref cost),
            ..
        } = event.kind
        {
            saturating_fetch_add(&self.spent_cost, cost.total_cost_microunits);
        }
        self.inner.emit(event)
    }
}

fn saturating_fetch_add(counter: &AtomicU64, delta: u64) {
    let _ = counter.fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
        Some(current.saturating_add(delta))
    });
}

/// Offline evaluation runner executing a dataset against one or more candidate targets
/// while capturing standardized [`ExecutionEvent`] telemetry and deterministic scores.
#[derive(Debug, Default, Clone, Copy)]
pub struct EvalRunner;

impl EvalRunner {
    pub async fn run(
        dataset: &EvalDataset,
        targets: Vec<EvalTarget>,
        scorer: Arc<dyn EvalScorer>,
        config: EvalRunConfig,
    ) -> Result<EvalRunOutput, EvalError> {
        validate_dataset(dataset)?;
        config.validate()?;
        if targets.is_empty() {
            return Err(EvalError::InvalidConfig {
                message: "eval runner requires at least one target".to_string(),
            });
        }
        let mut seen_targets = BTreeSet::new();
        for target in &targets {
            validate_target_id(&target.target_id)?;
            if !seen_targets.insert(target.target_id.as_str()) {
                return Err(EvalError::InvalidConfig {
                    message: format!("duplicate eval target_id: {}", target.target_id),
                });
            }
            if target.observer_recorder.is_some()
                && (target.cost_estimator.is_some() || target.policy_metadata.is_some())
            {
                return Err(EvalError::InvalidConfig {
                    message: format!(
                        "eval target '{}' cannot set cost_estimator or policy_metadata when observer_recorder is already provided",
                        target.target_id
                    ),
                });
            }
        }

        let case_limit = config
            .max_cases
            .map_or(dataset.cases.len(), |limit| limit.min(dataset.cases.len()));
        let selected_cases = &dataset.cases[..case_limit];

        let mut all_events = Vec::new();
        let mut all_scores = Vec::new();
        let mut reports = Vec::with_capacity(targets.len());

        for target in targets {
            let spent_cost = Arc::new(AtomicU64::new(0));
            let prepared = prepare_observed_target(&target, Arc::clone(&spent_cost))?;
            let driver = prepared.driver;
            let recorder = prepared.recorder;
            let tracks_cost_inline = prepared.tracks_cost_inline;
            let dropped_before = recorder.dropped_count();
            let semaphore = Arc::new(Semaphore::new(config.max_concurrency));
            let mut handles = Vec::new();
            let mut run_exec_ids = BTreeSet::new();
            let mut budget_stopped_cases = 0usize;

            for case in selected_cases {
                if let Some(budget) = config.max_advisory_cost_microunits {
                    if spent_cost.load(Ordering::Acquire) >= budget {
                        budget_stopped_cases += 1;
                        continue;
                    }
                }
                let permit = semaphore
                    .clone()
                    .acquire_owned()
                    .await
                    .expect("semaphore not closed");

                // Re-check budget after acquiring permit so max_concurrency=1 enforces strict cutoff.
                if let Some(budget) = config.max_advisory_cost_microunits {
                    if spent_cost.load(Ordering::Acquire) >= budget {
                        drop(permit);
                        budget_stopped_cases += 1;
                        continue;
                    }
                }

                let exec_id = generate_execution_id();
                run_exec_ids.insert(exec_id.clone());

                let driver = Arc::clone(&driver);
                let scorer = Arc::clone(&scorer);
                let recorder_ref = Arc::clone(&recorder);
                let spent_ref = Arc::clone(&spent_cost);
                let target_id = target.target_id.clone();
                let dataset_id = dataset.dataset_id.clone();
                let case = case.clone();
                let mode = config.mode;
                let need_post_cost_scan =
                    !tracks_cost_inline && config.max_advisory_cost_microunits.is_some();

                handles.push(tokio::spawn(async move {
                    let _permit = permit;
                    let mut req = case.request.clone();
                    req.metadata.execution_id = Some(exec_id.clone());
                    // Reserve space so eval_target/eval_case/eval_dataset are never evicted by MAX_EVENT_TAGS.
                    retain_user_tags_within_budget(&mut req.metadata.tags);
                    req.metadata
                        .tags
                        .insert("eval_target".to_string(), target_id.clone());
                    req.metadata
                        .tags
                        .insert("eval_case".to_string(), case.case_id.clone());
                    req.metadata
                        .tags
                        .insert("eval_dataset".to_string(), dataset_id);

                    let outcome = match mode {
                        EvalExecutionMode::Complete => driver.complete(req).await,
                        EvalExecutionMode::Stream => {
                            collect_stream_to_response(&*driver, req).await
                        }
                    };

                    if need_post_cost_scan {
                        if let Some(cost_microunits) =
                            find_execution_cost_microunits(&recorder_ref, &exec_id)
                        {
                            saturating_fetch_add(&spent_ref, cost_microunits);
                        }
                    }

                    let score = match outcome {
                        Ok(response) => scorer.score(&case, &response),
                        Err(err) => ScoreResult::new(
                            scorer.identity(),
                            false,
                            0.0,
                            Some(format!("execution failed: {:?}", err.failure_kind())),
                        ),
                    };

                    CaseScoreRecord {
                        execution_id: exec_id,
                        case_id: case.case_id,
                        target_id,
                        score,
                    }
                }));
            }

            let mut target_scores = Vec::with_capacity(handles.len());
            for handle in handles {
                let record = handle.await.map_err(|err| EvalError::Execution {
                    message: format!("eval worker task failed: {err}"),
                })?;
                target_scores.push(record);
            }

            let dropped_delta = recorder.dropped_count().saturating_sub(dropped_before);
            let target_events: Vec<ExecutionEvent> = recorder
                .events()
                .into_iter()
                .filter(|ev| run_exec_ids.contains(ev.execution_id.as_str()))
                .collect();

            let mut report =
                aggregate_single_target(&target.target_id, &target_events, &target_scores);
            report.budget_stopped_cases = budget_stopped_cases;
            if dropped_delta > 0 {
                report.warnings.push(format!(
                    "observer recorder dropped {dropped_delta} events during target '{}' run; metrics and budget accounting may be incomplete",
                    target.target_id
                ));
            }

            reports.push(report);
            all_events.extend(target_events);
            all_scores.extend(target_scores);
        }

        Ok(EvalRunOutput {
            comparison: BenchmarkComparison {
                dataset_id: dataset.dataset_id.clone(),
                dataset_version: dataset.dataset_version.clone(),
                task_class: dataset.task_class.clone(),
                targets: reports,
            },
            events: all_events,
            scores: all_scores,
        })
    }
}

fn validate_target_id(target_id: &str) -> Result<(), EvalError> {
    if target_id.trim().is_empty() {
        return Err(EvalError::InvalidConfig {
            message: "eval target_id must be non-empty".to_string(),
        });
    }
    if target_id != target_id.trim() {
        return Err(EvalError::InvalidConfig {
            message: "eval target_id must not have leading or trailing whitespace".to_string(),
        });
    }
    if target_id.chars().count() > MAX_TAG_VALUE_CHARS {
        return Err(EvalError::InvalidConfig {
            message: format!(
                "eval target_id exceeds maximum length of {MAX_TAG_VALUE_CHARS} characters"
            ),
        });
    }
    if redact_secrets_text(target_id) != target_id {
        return Err(EvalError::InvalidConfig {
            message: "eval target_id must not contain secret-like patterns".to_string(),
        });
    }
    Ok(())
}

fn retain_user_tags_within_budget(tags: &mut BTreeMap<String, String>) {
    tags.remove("eval_target");
    tags.remove("eval_case");
    tags.remove("eval_dataset");
    let max_user_tags = MAX_EVENT_TAGS.saturating_sub(RESERVED_EVAL_TAG_COUNT);
    while tags.len() > max_user_tags {
        if let Some(last_key) = tags.keys().next_back().cloned() {
            tags.remove(&last_key);
        } else {
            break;
        }
    }
}

struct PreparedTarget {
    driver: Arc<dyn LlmDriver>,
    recorder: Arc<RecordingExecutionEventSink>,
    tracks_cost_inline: bool,
}

fn prepare_observed_target(
    target: &EvalTarget,
    spent_cost: Arc<AtomicU64>,
) -> Result<PreparedTarget, EvalError> {
    if let Some(recorder) = &target.observer_recorder {
        return Ok(PreparedTarget {
            driver: Arc::clone(&target.driver),
            recorder: Arc::clone(recorder),
            tracks_cost_inline: false,
        });
    }
    let recorder = Arc::new(RecordingExecutionEventSink::with_capacity(
        taiyi_llm_observe::MAX_CHANNEL_CAPACITY,
    )?);
    let tracking_sink = Arc::new(CostTrackingSink {
        inner: Arc::clone(&recorder),
        spent_cost,
    });
    let mut builder = ReliableLlmDriverBuilder::new(SingleDriverFactory {
        driver: Arc::clone(&target.driver),
    })
    .routes(vec![LlmRoute::new(
        target.target_id.clone(),
        target.provider_id.clone(),
        target.model.clone(),
    )])
    .policy(LlmFallbackPolicy {
        max_attempts_per_route: 1,
        ..Default::default()
    })
    .execution_observer(tracking_sink as Arc<dyn ExecutionEventSink>);

    if let Some(estimator) = &target.cost_estimator {
        builder = builder.advisory_cost_estimator(Arc::clone(estimator));
    }
    if let Some(policy) = &target.policy_metadata {
        builder = builder.execution_policy_metadata(policy.clone());
    }

    let wrapped = builder.build().map_err(|err| EvalError::InvalidConfig {
        message: format!("failed to build observed eval target: {err}"),
    })?;
    Ok(PreparedTarget {
        driver: Arc::new(wrapped),
        recorder,
        tracks_cost_inline: true,
    })
}

fn find_execution_cost_microunits(
    recorder: &RecordingExecutionEventSink,
    execution_id: &str,
) -> Option<u64> {
    recorder.events().into_iter().rev().find_map(|ev| {
        if ev.execution_id != execution_id {
            return None;
        }
        match ev.kind {
            ExecutionEventKind::ExecutionCompleted {
                advisory_cost: Some(cost),
                ..
            } => Some(cost.total_cost_microunits),
            _ => None,
        }
    })
}

async fn collect_stream_to_response(
    driver: &dyn LlmDriver,
    req: taiyi_llm_core::LlmRequest,
) -> Result<LlmResponse, LlmError> {
    let mut stream = driver.stream(req);
    let mut text_buf = String::new();
    let mut thinking_buf = String::new();
    let mut total_buf_bytes = 0usize;
    let mut tool_order: Vec<String> = Vec::new();
    let mut tool_names: BTreeMap<String, String> = BTreeMap::new();
    let mut tool_args: BTreeMap<String, String> = BTreeMap::new();
    let mut latest_usage: Option<LlmUsage> = None;
    let mut finish_reason: Option<LlmFinishReason> = None;

    while let Some(item) = stream.next().await {
        match item? {
            LlmStreamEvent::MessageStart => {}
            LlmStreamEvent::TextDelta(delta) => {
                total_buf_bytes = total_buf_bytes.saturating_add(delta.len());
                if total_buf_bytes > MAX_STREAM_BUFFER_BYTES {
                    return Err(stream_limit_error());
                }
                text_buf.push_str(&delta);
            }
            LlmStreamEvent::ThinkingDelta(delta) => {
                total_buf_bytes = total_buf_bytes.saturating_add(delta.len());
                if total_buf_bytes > MAX_STREAM_BUFFER_BYTES {
                    return Err(stream_limit_error());
                }
                thinking_buf.push_str(&delta);
            }
            LlmStreamEvent::ToolCallStart { id, name } => {
                if tool_names.contains_key(&id) {
                    return Err(LlmError::provider(
                        LlmFailureKind::SchemaMismatch,
                        None,
                        None,
                        None,
                        Some("duplicate streamed tool call id".to_string()),
                        None,
                    ));
                }
                tool_order.push(id.clone());
                tool_names.insert(id.clone(), name);
                tool_args.entry(id).or_default();
            }
            LlmStreamEvent::ToolCallArgumentsDelta { id, delta } => {
                let Some(buf) = tool_args.get_mut(&id) else {
                    return Err(LlmError::provider(
                        LlmFailureKind::SchemaMismatch,
                        None,
                        None,
                        None,
                        Some(
                            "streamed tool call arguments arrived before ToolCallStart".to_string(),
                        ),
                        None,
                    ));
                };
                total_buf_bytes = total_buf_bytes.saturating_add(delta.len());
                if total_buf_bytes > MAX_STREAM_BUFFER_BYTES {
                    return Err(stream_limit_error());
                }
                buf.push_str(&delta);
            }
            LlmStreamEvent::ToolCallEnd { .. } => {}
            LlmStreamEvent::Usage(usage) => latest_usage = Some(usage),
            LlmStreamEvent::MessageEnd { finish_reason: fr } => finish_reason = fr,
        }
    }

    let mut content = Vec::new();
    if !thinking_buf.is_empty() {
        content.push(LlmContentBlock::Thinking(thinking_buf));
    }
    if !text_buf.is_empty() {
        content.push(LlmContentBlock::Text(text_buf));
    }

    let mut tool_calls = Vec::with_capacity(tool_order.len());
    for id in tool_order {
        let name = tool_names.remove(&id).unwrap_or_default();
        let raw_args = tool_args.remove(&id).unwrap_or_default();
        let arguments_json = if raw_args.trim().is_empty() {
            serde_json::json!({})
        } else {
            serde_json::from_str(&raw_args).map_err(|_| {
                LlmError::provider(
                    LlmFailureKind::SchemaMismatch,
                    None,
                    None,
                    None,
                    Some("invalid streamed tool call arguments JSON".to_string()),
                    None,
                )
            })?
        };
        tool_calls.push(LlmToolCall {
            id,
            name,
            arguments_json,
        });
    }

    Ok(LlmResponse {
        message: LlmAssistantMessage {
            content,
            tool_calls,
        },
        usage: latest_usage,
        finish_reason,
        raw_provider_response: None,
    })
}

fn stream_limit_error() -> LlmError {
    LlmError::provider(
        LlmFailureKind::NonRetryable,
        None,
        None,
        None,
        Some("streamed response exceeded evaluation buffer byte limit".to_string()),
        None,
    )
}
