# Taiyi LLM Test Coverage Matrix

> 日期：2026-05-31
> 版本：v0.1

| Capability | Crate | Test Target | Evidence | Status |
| --- | --- | --- | --- | --- |
| Core request contract | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | request tests from M1 completion | Covered |
| Core response/tool contract | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | response/tool tests from M1 completion | Covered |
| Core error redaction and failure kind | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | error tests from M1 completion | Covered |
| Stream contract shape | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | stream test from M1 completion | Covered |
| OpenAI-compatible mapping | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test openai_compatible_driver_smoke -q` | 3 passed in M2 completion | Covered |
| Anthropic mapping | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test anthropic_driver_smoke -q` | 3 passed in M2 completion | Covered |
| Static deterministic adapter | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test static_driver_smoke -q` | 4 passed in M2 completion | Covered |
| Provider error classification | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test provider_error_classification -q` | 3 passed in M2 completion | Covered |
| Credential pool and rotation | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test credential_pool_smoke -q` | 8 passed in M3 completion | Covered |
| Reliable retry/fallback/suppress | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test reliable_driver_smoke -q` | 13 passed in M3 completion | Covered |
| Fallback event sink | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test fallback_event_sink_smoke -q` | 3 passed in M3 completion | Covered |
| Runtime provider/profile config | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test runtime_config_smoke -q` | 8 passed in M4 completion | Covered |
| Fallback chain validation | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test fallback_chain_validation -q` | 12 passed in M4 completion | Covered |
| Bridge fixtures | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | 5 passed in M4 completion | Covered |
| Optional YAML parser | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --features yaml --test runtime_config_yaml -q` | 1 passed in M4 completion | Covered |
| Workspace release gate | workspace | `cargo test --workspace -q` | 77 passed in M5 validation | Covered |
| Host dependency boundary | workspace | `rg -n "agentos|zen-agent|tyagent|ChatModelPort|ModelRunner" crates` | no matches in M5 validation | Covered |
| Secret leakage boundary | workspace | `rg -n "sk-test-secret|sk-live-secret|Bearer token-value|x-api-key" crates docs examples` | allowlist documented in M5 validation | Covered |
