# Taiyi LLM Test Coverage Matrix

> 日期：2026-05-31
> 版本：v0.2 M5

| Capability | Crate | Test Target | Evidence | Status |
| --- | --- | --- | --- | --- |
| Core request contract | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | request tests from M1 completion | Covered |
| Core response/tool contract | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | response/tool tests from M1 completion | Covered |
| Core error redaction and failure kind | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | error tests from M1 completion | Covered |
| Stream contract shape | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | stream test from M1 completion | Covered |
| OpenAI-compatible mapping | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test openai_compatible_driver_smoke -q` | 3 passed in M2 completion | Covered |
| Anthropic mapping | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test anthropic_driver_smoke -q` | 3 passed in M2 completion | Covered |
| Static deterministic adapter | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test static_driver_smoke -q` | 4 passed in M2 completion | Covered |
| Provider error classification | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test provider_error_classification -q` | 4 passed in v0.2 M2 validation | Covered |
| Anthropic bounded/redacted error body parity | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test provider_error_classification -q` | `anthropic_error_excerpt_is_bounded_and_redacts_x_api_key_shape` covered in v0.2 M2 | Covered |
| Credential pool and rotation | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test credential_pool_smoke -q` | 8 passed in M3 completion | Covered |
| Reliable retry/fallback/suppress | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test reliable_driver_smoke -q` | 13 passed in M3 completion | Covered |
| Fallback event sink | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test fallback_event_sink_smoke -q` | 3 passed in M3 completion | Covered |
| Runtime provider/profile config | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test runtime_config_smoke -q` | 8 passed in M4 completion | Covered |
| Fallback chain validation | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test fallback_chain_validation -q` | 12 passed in M4 completion | Covered |
| Bridge fixtures | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | 11 passed in v0.2 M2 validation | Covered |
| AgentOS decision request fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | host decision request fixture covered with JSON object response format | Covered |
| AgentOS provider error projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | provider error projection fixture covered without secret leakage | Covered |
| AgentOS fallback event projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | fallback event projection fixture covered for host event sink input | Covered |
| AgentOS runtime config projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | runtime config projection fixture validates with host route shape | Covered |
| AgentOS bridge request/response/error/event/config projection | AgentOS host | `cargo test -p agentos-llm-bridge -q` | M5 validation rerun passed in `E:\taiyi-soft\tyagent-os\agentos` | Covered |
| AgentOS provider main path wiring | AgentOS host | `cargo test -p agentos-provider --test taiyi_bridge_factory -q` | M5 validation rerun passed: 3 tests | Covered |
| zen-agent tool-call request/response fixtures | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | tool-call request and response fixtures deserialize to shared contracts | Covered |
| zen-agent provider error projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | provider error projection fixture covered without operator secret leakage | Covered |
| zen-agent runtime config projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | runtime config projection fixture validates with tool-calling capability | Covered |
| zen-agent bridge request/response/tool/error/event/config projection | zen-agent host | `cargo test -p zen-agent-llm-bridge -q` | M5 validation rerun passed in `E:\taiyi-soft\zen-agent` | Covered |
| zen-agent service rollback wiring | zen-agent host | `cargo test -p zen-agent-service -q` | M5 validation rerun passed; rollback flag wiring remains in `ZEN_AGENT_LLM_PROVIDER_IMPL` | Covered |
| zen-agent adapter parity | zen-agent host | `cargo test -p zen-agent-adapters --test openai_compatible_chat_model_smoke -q`; `cargo test -p zen-agent-adapters --test anthropic_compatible_chat_model_smoke -q` | M5 validation rerun passed: 7 OpenAI tests and 6 Anthropic tests | Covered |
| Optional YAML parser | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --features yaml --test runtime_config_yaml -q` | 1 passed in M4 completion | Covered |
| Workspace release gate | workspace | `cargo test --workspace -q` | M5 validation rerun passed | Covered |
| Host dependency boundary | workspace | `rg -n "agentos|zen-agent|tyagent|ChatModelPort|ModelRunner" crates` | M5 validation rerun passed: no matches | Covered |
| Secret leakage boundary | workspace | `rg -n "sk-test-secret|sk-live-secret|Bearer token-value|x-api-key" crates docs examples` | M5 validation rerun passed with documented allowlist matches only | Covered |
