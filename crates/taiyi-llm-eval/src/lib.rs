//! Offline evaluation harness, deterministic scorers, and execution-event replay
//! analyzer for the Taiyi shared LLM provider runtime.

pub mod dataset;
pub mod error;
pub mod replay;
pub mod report;
pub mod runner;
pub mod scorer;

pub use dataset::{
    parse_dataset_json, validate_dataset, EvalCase, EvalDataset, EvalExpectation, JsonFieldSpec,
    JsonFieldType, JsonObjectSchema, TaskClass, ToolCallExpectation, EVAL_DATASET_SCHEMA_VERSION,
    MAX_DATASET_CASES,
};
pub use error::EvalError;
pub use replay::{ReplayAnalyzer, ReplayGroupBy, ReplayReport};
pub use report::{
    percentile_u64, wilson_95_interval, BenchmarkComparison, CaseScoreRecord, EvalTargetReport,
    WilsonInterval,
};
pub use runner::{
    EvalExecutionMode, EvalRunConfig, EvalRunOutput, EvalRunner, EvalTarget, MAX_EVAL_CONCURRENCY,
};
pub use scorer::{
    CompositeMode, CompositeScorer, EvalScorer, ExactMatchScorer, ExpectationDispatchScorer,
    JsonSchemaScorer, ScoreResult, ScorerIdentity, ScorerKind, ToolCallScorer,
};
