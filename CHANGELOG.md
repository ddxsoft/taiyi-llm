# Changelog

All notable changes to `taiyi-llm` are documented in this file.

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
