# Changelog

All notable changes to `taiyi-llm` are documented in this file.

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
