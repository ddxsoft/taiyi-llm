# Changelog

All notable changes to `taiyi-llm` are documented in this file.

## [0.5.1] - 2027-01-02

### Added
- **Adapter shared hardening (`taiyi-llm-adapters`)**:
  - Upgraded `error_classification::bounded_body_excerpt` to match `taiyi-llm-observe::sanitize` redaction parity (covering `x-goog-api-key`, `x-api-key`, `Authorization` schemes, `?key=`/`?token=`, `password`/`passwd`, JSON-escaped quotes, and 8 case-insensitive key prefixes, UTF-8 safe and idempotent across both JSON and truncated/plain-text bodies).
  - Extended `classify_provider_error` body-keyword matching for Gemini (`token count exceeds`, `exceeds the maximum number of tokens`, `input token count`, `response_schema`, `response_json_schema`, `function_declarations`, `malformed_function_call`, `quota_exceeded`, `daily limit`) and OpenAI Responses (`context_length_exceeded`, `insufficient_quota`, `billing_hard_limit`, `invalid_json_schema`, `max_tokens_exceeded`), while `gemini.rs` maps embedded gRPC error statuses (`UNAUTHENTICATED`, `PERMISSION_DENIED`, `INVALID_ARGUMENT`, `RESOURCE_EXHAUSTED`, `UNAVAILABLE`, `DEADLINE_EXCEEDED`) when numeric HTTP `code` is absent.
  - Upgraded internal `sse::Parser::eof` to `on_eof(&mut self, cx) -> Vec<Result<LlmStreamEvent, LlmError>>` with `Decoder::flush` so sentinel-less SSE protocols (Gemini) close cleanly on EOF while sentinel-based protocols retain strict truncation detection.
  - Added Responses (`input_image`) and Gemini (`inlineData`) image encoders with strict block-vs-data-URI MIME matching and pre-decode cumulative byte-budget OOM guards.
- **Native OpenAI Responses API adapter (`taiyi-llm-adapters::openai_responses`)**:
  - Added `OpenAiResponsesDriver` and `OpenAiResponsesDriverConfig` supporting non-streaming and SSE streaming `POST {base_url}/responses`, `instructions`, flattened `input` items, `tools`/`tool_choice`, `text.format` (`json_object`/`json_schema`) + `text.verbosity`, `reasoning` summaries, granular `cached_tokens`/`reasoning_tokens` usage, default stateless `store: Some(false)` (`.with_store(Option<bool>)`), and allowlisted `provider_options`.
  - Fails fast with `LlmError::Unsupported` for unsupported `stop_sequences` and `seed`.
- **Native Google Gemini API adapter (`taiyi-llm-adapters::gemini`)**:
  - Added `GeminiDriver` and `GeminiDriverConfig` supporting `POST {base_url}/models/{model}:generateContent` and `:streamGenerateContent?alt=sse`, strict `x-goog-api-key` header-only auth (never URL query params), path-safe model normalization, `systemInstruction`, multi-turn `functionCall`/`functionResponse` (consecutive `Tool` merging, `tool_call_id -> name` resolution, collision-free synthetic `gemini_call_{n}` IDs), `parametersJsonSchema`/`responseJsonSchema`, `seed <= i32::MAX`, `stopSequences <= 5`, and `thinking_config` allowlist.
  - Normalized `usageMetadata` so `output_tokens = candidatesTokenCount + thoughtsTokenCount` (preserving `reasoning_tokens <= output_tokens` for provider-agnostic `taiyi-llm-catalog` cost math) and promoted `STOP` with function calls to `LlmFinishReason::ToolCalls`.
- **Config, catalog & E2E verification (`taiyi-llm-config`, `taiyi-llm-catalog`, `taiyi-llm-eval`)**:
  - Added `OpenAiResponses` (canonical `open_ai_responses`, deserialize alias `openai_responses`) and `Gemini` (`gemini`) to `taiyi-llm-config::LlmProviderKind` and `taiyi-llm-catalog::ProviderKind`, plus `x-goog-api-key` to catalog forbidden metadata keys.
  - Added `examples/catalog/openai_responses.json` and `examples/catalog/gemini.json` fixtures and end-to-end `wiremock` observability/cost/eval verification in `taiyi-llm-eval`.

### Changed
- Bumped all 7 workspace crates to `0.5.1` with zero new external dependencies and zero `taiyi-llm-core` contract changes.

### Migration Notes
- **Exhaustive enum matches (`taiyi-llm-config` / `taiyi-llm-catalog`)**: Rust callers with exhaustive `match` arms on `LlmProviderKind` or `ProviderKind` should add arms for `OpenAiResponses` and `Gemini`. Existing JSON/YAML configs and catalog fixtures remain 100% backward compatible.
- **Image data URI strictness (`taiyi-llm-adapters`)**: Passing an `LlmContentBlock::Image` whose outer `media_type` disagrees with the MIME type inside a `data:<mime>;base64,...` URL now fails fast with `LlmError::Unsupported`.

## [0.5.0] - 2026-12-31

### Added
- **Core contract evolution (`taiyi-llm-core`)**:
  - Added `LlmUsageSource` (`ProviderReported` / `Estimated` / `Unknown`) and granular non-overlapping usage fields (`cached_input_tokens`, `cache_creation_input_tokens`, `reasoning_tokens`, `source`) with `Default` on `LlmUsage`.
  - Added `LlmResponseFormat::JsonSchema { name, schema, strict }` (`strict: bool`, `#[serde(default)]` defaults to `false`), `LlmToolChoice` (`Auto` / `None` / `Required` / `Tool { name }`), `top_p`, `stop_sequences`, `seed`, `LlmRequest::new`, `Default`, and chain builders on `LlmRequest`.
  - Added `execution_id` and `parent_execution_id` on `LlmRequestMetadata`.
  - Added `LlmProviderError`, `LlmError::provider_with_source`, `.as_provider()`, `.failure_kind()`, `.status()`, and unified `.retry_after_ms()`.
- **Adapter protocol parity & Anthropic streaming usage merge (`taiyi-llm-adapters`)**:
  - Added shared pre-flight validation for `temperature`, `top_p`, `stop_sequences`, `tool_choice`, and `JsonSchema`.
  - OpenAI-compatible maps `JsonSchema`, `tool_choice`, `top_p`, `stop`, and `seed` (`<= i64::MAX`), and parses `cached_tokens` / `reasoning_tokens` (`LlmUsageSource::ProviderReported`).
  - Anthropic maps `tool_choice`, `top_p`, and `stop_sequences`, rejects `JsonSchema` / `seed` fail-fast with `Unsupported`, normalizes separate cache token fields into total `input_tokens`, and merges streaming usage across `message_start` and `message_delta` (preserving `finish_reason` when subsequent `stop_reason` is `null`).
- **Catalog granular pricing, capabilities & cost bridge (`taiyi-llm-catalog`)**:
  - Added `cached_input_token_price`, `cache_creation_input_token_price`, and `reasoning_token_price` to `ModelCost` and corresponding microunit fields (`cached_input_cost_microunits`, `cache_creation_input_cost_microunits`, `reasoning_cost_microunits`) on `CostEstimate` (non-overlapping `u128` math, clamping, and currency consistency across all 5 price fields).
  - Added `supports_structured_outputs`, `supports_reasoning`, and `supports_prompt_caching` on `ModelCapabilities`, `needs_structured_outputs`, `needs_reasoning`, and `needs_prompt_caching` on `CapabilityRequirement`, and `StructuredOutputsUnsupported`, `ReasoningUnsupported`, and `PromptCachingUnsupported` on `UnsupportedCapabilityReason`.
  - Added `CostEstimate::to_advisory_summary()` and `CatalogCostEstimator` implementing `taiyi_llm_observe::AdvisoryCostEstimator` (added `taiyi-llm-observe` path dependency to `taiyi-llm-catalog` and `taiyi-llm-reliable`).
- **Execution observability crate (`taiyi-llm-observe`)**:
  - Added versioned `ExecutionEvent` (`schema_version = 1`), all 11 `ExecutionEventKind` lifecycle variants, `ObserverMode::{BestEffort, RequiredAudit}`, `ExecutionPolicyMetadata`, `AdvisoryCostSummary`, `AdvisoryCostEstimator`, and `generate_execution_id()`.
  - Added idempotent UTF-8-safe secret redaction and bounding (`sanitize_event`, `redact_secrets_text`, URL/markup delimiters, header/query/kv params, JSON-escaped quotes, normalized tag-key denylist).
  - Added non-blocking `BoundedChannelEventSink`, `RecordingExecutionEventSink`, `FanoutExecutionEventSink`, `NoopExecutionEventSink`, symmetric `encode_events_jsonl`/`decode_events_jsonl` (`MAX_JSONL_BYTES = 16 MiB`, `MAX_JSONL_EVENTS = 65_536`), and optional `tracing` feature (`TracingExecutionEventSink`, zero `tracing` dependency with `--no-default-features`).
- **Full-lifecycle observability integration (`taiyi-llm-reliable`)**:
  - Added opt-in `.execution_observer(...)`, `.observer_mode(...)`, `.advisory_cost_estimator(...)`, and `.execution_policy_metadata(...)` on `ReliableLlmDriverBuilder` with zero overhead when unset.
  - Instrumented `complete()` and `stream()` with `StreamObservationGuard` and `CompleteObservationGuard` guaranteeing strict `1 ExecutionStarted : 1 ExecutionCompleted` pairing across success, failure, admission rejection, deadline expiration, pre-cancellation, and mid-stream drop cancellation.
- **Offline evaluation & replay crate (`taiyi-llm-eval`)**:
  - Added versioned `EvalDataset` validation, deterministic scorers (`ExactMatchScorer`, `JsonSchemaScorer`, Kuhn bipartite `ToolCallScorer`, `ExpectationDispatchScorer`, `CompositeScorer`), `EvalRunner` (complete/stream modes, controlled concurrency, advisory cost budget cutoff, reserved eval tags), `ReplayAnalyzer`, Wilson 95% confidence intervals, exact nearest-rank percentiles, and JSON/Markdown `BenchmarkComparison` rendering.
  - Added two offline benchmark fixtures (`agentos_json_decision_v1.json`, `zen_agent_tool_call_v1.json`) and dual-host-style `wiremock` end-to-end integration tests.
- **CI upgrade**:
  - Removed `-A clippy::result_large_err` from `.github/workflows/ci.yml` and added `taiyi-llm-observe --no-default-features` check & test steps.

### Changed
- Boxed `LlmError::Provider(Box<LlmProviderError>)` (`size_of::<LlmError>() <= 40`), preserving 1-hop `std::error::Error::source()` semantics and eliminating `clippy::result_large_err` workspace-wide.
- Replaced unmaintained `serde_yaml = "0.9"` with `serde_yaml_ng = "0.10"` behind `taiyi-llm-config::parse_runtime_config_yaml_checked` (reporting line/column only without echoing raw YAML values).
- Bumped all 7 workspace crates to `0.5.0`.

### Removed
- Removed deprecated `taiyi-llm-config::parse_runtime_config_yaml`.

### Migration Notes
- **Rust source compatibility (`taiyi-llm-core` / `taiyi-llm-catalog`)**:
  - Update direct `match LlmError::Provider { .. }` patterns to `LlmError::Provider(err)` (or use `err.as_provider()` / `err.failure_kind()` / `err.retry_after_ms()`). Existing `LlmError::provider(...)` constructor calls remain compatible.
  - Add `..Default::default()` to hand-written struct literals for `LlmRequest`, `LlmUsage`, `LlmRequestMetadata`, `ModelCost`, `CostEstimate`, `ModelCapabilities`, and `CapabilityRequirement`.
  - Add arms for `LlmResponseFormat::JsonSchema { .. }` and `UnsupportedCapabilityReason::{StructuredOutputsUnsupported, ReasoningUnsupported, PromptCachingUnsupported}` in exhaustive matches.
- **`taiyi-llm-config` YAML feature**:
  - Replace any remaining `parse_runtime_config_yaml` calls with `parse_runtime_config_yaml_checked`.
  - `RuntimeConfigError::ParseError { message }` no longer forwards raw `serde_yaml` error text; it now returns only line/column info (`"invalid YAML runtime config at line X column Y"` or `"invalid YAML runtime config"`).
- **Behavioral changes (`taiyi-llm-adapters`)**:
  - Anthropic `LlmUsage::input_tokens` (and `total_tokens`) is now normalized to include `cache_read_input_tokens` + `cache_creation_input_tokens`; remove any host-side cache addition to avoid double-counting.
  - Pre-flight request validation is stricter and fails fast with `LlmError::Unsupported` for invalid `temperature`, `top_p`, `stop_sequences`, `tool_choice`, `JsonSchema`, OpenAI `seed > i64::MAX`, and Anthropic `JsonSchema`/`seed`.
- **Backward compatibility**:
  - Legacy JSON/YAML runtime configs, legacy `ModelCatalog` JSON fixtures, and unconfigured `ReliableLlmDriver` behavior remain 100% compatible.

## [0.4.8] - 2026-12-31

### Added
- **Shared HTTP client & stream idle timeout (`taiyi-llm-adapters`)**:
  - Added `SharedHttpClient` and `HttpClientConfig` with `with_http_client(...)` on both `OpenAiCompatibleDriver` and `AnthropicDriver` for connection-pool and TLS session reuse across routes and credential rotations.
  - Added opt-in per-chunk SSE idle timeout via `with_stream_idle_timeout_ms(u64)`, separating header establishment timeout from chunk-to-chunk stall detection.
  - Extracted shared `http_common` transport helpers across both HTTP adapters.
- **Mainstream protocol parity & multimodal image input (`taiyi-llm-adapters`)**:
  - Added `with_stream_include_usage(bool)` on `OpenAiCompatibleDriver` (default `true`) and omitted `"tool_calls"` on empty `Assistant` tool-call lists for strict OpenAI-compatible endpoints.
  - Added OpenAI-compatible reasoning output parsing (`reasoning_content` / `reasoning` → `LlmContentBlock::Thinking` & `LlmStreamEvent::ThinkingDelta`).
  - Added default support for `LlmContentBlock::Image` (`Bytes` base64 and `http(s)` `Url`) in `User` messages (and Anthropic `Tool` results), guarded by `ImageInputPolicy` (MIME allowlist, URL scheme checks, single/total byte caps). `system` / `Assistant` images, invalid MIME types, `file://` URLs, and oversized payloads return `LlmError::Unsupported`.
- **Reliability upgrades (`taiyi-llm-reliable`)**:
  - Added opt-in `BackoffStrategy::ExponentialWithJitter { base_ms, max_ms, jitter_ratio_bps }` via `ReliableLlmDriverBuilder::backoff_strategy(...)` (default remains `BackoffStrategy::Linear`).
  - Upgraded `ProfileSuppressRegistry` to `std::sync::Mutex` and added opt-in single-probe `HalfOpen` recovery via `ReliableLlmDriverBuilder::half_open_probe(true)` with RAII drop safety.
  - Upgraded `LlmFallbackEvent::diagnostic_code` to extract structured JSON error codes (`error.code` / `error.type` / `code` / `type`) instead of degenerating to `"error"`.
  - Avoided unnecessary `LlmRequest` cloning on single-route single-attempt paths.
- **Configuration parity & YAML decoupling (`taiyi-llm-config`)**:
  - Added optional `#[serde(default)]` runtime fields to `LlmFallbackPolicyConfig` (`total_timeout_ms`, `max_concurrent_requests`, `credential_cooldown`, `backoff`, `half_open_probe`) and `LlmProviderRequestDefaults` (`connect_timeout_ms`, `stream_idle_timeout_ms`, `include_stream_usage`) with validation (including `MAX_CONCURRENT_REQUESTS` upper bound) and non-consuming `&self` helpers (`to_policy`, `to_backoff_strategy`, `to_credential_cooldown_policy`).
  - Added `parse_runtime_config_yaml_checked` returning `RuntimeConfigError` and deprecated `parse_runtime_config_yaml` ahead of removing `serde_yaml` in `v0.5.0`.

### Migration Notes
- **Rust source compatibility (`taiyi-llm-config`)**: Downstream Rust callers constructing `LlmFallbackPolicyConfig` or `LlmProviderRequestDefaults` with struct literals should add `..Default::default()`, and exhaustive `match` arms on `RuntimeConfigError` should handle `InvalidFallbackPolicy` and `ParseError`. Serialized JSON/YAML configs remain 100% backward compatible.
- **Image input**: Valid `User` (and Anthropic `Tool`) `LlmContentBlock::Image` requests are now encoded and sent by default instead of returning `Unsupported`.

## [0.4.7] - 2026-12-31

### Fixed
- **OpenAI-compatible streaming**: Defer `LlmStreamEvent::MessageEnd` until `[DONE]` so trailing `usage` chunks arrive before `MessageEnd` and are never dropped by `AdmissionStream` / `DeadlineStream`; close open tool calls on any terminal `finish_reason` (not only `tool_calls`).
- **Anthropic protocol & thinking blocks**:
  - Merge consecutive `LlmMessage::Tool` messages into a single `role: "user"` message containing multiple `tool_result` blocks for parallel tool calls.
  - Parse `thinking` / `redacted_thinking` blocks in non-streaming responses and `thinking_delta` / `signature_delta` in streaming responses.
  - Explicitly reject `LlmResponseFormat::JsonObject` with `LlmError::Unsupported` instead of silently ignoring it.
- **Error classification & secret redaction**:
  - Prioritize deterministic HTTP statuses (`401`/`403`, `429`, `408`/`5xx`) before body keyword heuristics so responses mentioning `"schema"` are not misclassified as `SchemaMismatch`.
  - Fix `redact_bearer_tokens` so quoted JSON strings like `"Bearer tok-..."` are reliably redacted without corrupting formatting; extend key prefix redaction (`gsk_`, `xai-`, `AIza`, `hf_`) and JSON secret keys (`access_token`, `secret`).
  - Strip URLs (`err.without_url()`) from `reqwest` send errors in both HTTP adapters.
- **Catalog loader & cost validation**:
  - Remove compile-time `CARGO_MANIFEST_DIR` relative-path fallback from `load_model_catalog_json_file` and add `load_and_validate_model_catalog_json_file`.
  - Allow `amount_microunits == 0` in `validate_model_catalog` so local/free models can participate in cost-ordered route selection, and use `u128` intermediate math + `saturating_add` in cost estimation.

### Added
- Public repository infrastructure: GitHub Actions CI workflow (`.github/workflows/ci.yml`), dual `LICENSE-MIT` / `LICENSE-APACHE` files, and `CHANGELOG.md`.
- Archived legacy root-level design drafts under `docs/archive/`.

## [0.4.6] - 2026-10-27
- Added opt-in in-process concurrency admission (`max_concurrent_requests`) to `ReliableLlmDriver`.

## [0.4.5] - 2026-10-27
- Added opt-in in-process credential cooldown (`CredentialCooldownPolicy`).

## [0.4.4] - 2026-10-27
- Added optional total wall-clock request deadline (`metadata.total_timeout_ms`) and `LlmError::DeadlineExceeded`.

## [0.4.3] - 2026-10-27
- Separated request-level errors from shared route suppression; added bounded `Retry-After` handling and noop default fallback event sink.

## [0.4.1] - 2026-10-25
- Runtime hardening for incremental SSE streaming, transport byte budgets, credential pool rotation, and error redaction.

## [0.4.0] - 2026-06-02
- Introduced `taiyi-llm-catalog` for model catalog, capability validation, cost estimation, and deterministic route selection.

## [0.3.0] - 2026-06-01
- Added streaming support for OpenAI-compatible and Anthropic adapters and streaming reliability boundaries.

## [0.2.1] - 2026-06-01
- Hardened OpenAI-compatible, Anthropic, reliability, and runtime config contracts.

## [0.2.0] - 2026-06-01
- Host provider migration for AgentOS and zen-agent.

## [0.1.0] - 2026-05-31
- Initial shared LLM provider runtime workspace (`core`, `adapters`, `reliable`, `config`).
