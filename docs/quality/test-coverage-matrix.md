# Taiyi LLM Test Coverage Matrix

> 日期：2026-06-01
> 版本：v0.2.1 M5

| Capability | Crate | Test Target | Evidence | Status |
| --- | --- | --- | --- | --- |
| Core request contract | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | request tests from M1 completion | Covered |
| Core response/tool contract | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | response/tool tests from M1 completion | Covered |
| Core error redaction and failure kind | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | error tests from M1 completion | Covered |
| Stream contract shape | `taiyi-llm-core` | `cargo test -p taiyi-llm-core -q` | stream test from M1 completion | Covered |
| OpenAI-compatible JSON mode/tool-call/empty-content hardening | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test openai_compatible_driver_smoke -q` | 11 passed in v0.2.1 M5 baseline rerun | Covered |
| Anthropic tool-use/stop-reason/usage hardening | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test anthropic_driver_smoke -q` | 9 passed in v0.2.1 M5 baseline rerun | Covered |
| Static deterministic adapter | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test static_driver_smoke -q` | 4 passed in M2 completion | Covered |
| Provider error classification refinement | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test provider_error_classification -q` | 9 passed in v0.2.1 M5 baseline rerun; covers schema mismatch and quota exceeded | Covered |
| Anthropic bounded/redacted error body parity | `taiyi-llm-adapters` | `cargo test -p taiyi-llm-adapters --test provider_error_classification -q` | covered inside v0.2.1 provider error classification rerun | Covered |
| Credential pool and rotation | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test credential_pool_smoke -q` | 8 passed in M3 completion | Covered |
| Reliable retry/fallback/suppress | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test reliable_driver_smoke -q` | 13 passed in M3 completion | Covered |
| Fallback event sink | `taiyi-llm-reliable` | `cargo test -p taiyi-llm-reliable --test fallback_event_sink_smoke -q` | 3 passed in M3 completion | Covered |
| Runtime config defaults and validation | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test runtime_config_smoke -q` | M4 completion; final M5 rerun pending | Covered |
| Fallback chain validation | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test fallback_chain_validation -q` | 14 passed in v0.2.1 M5 baseline rerun | Covered |
| v0.2.1 bridge fixtures | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | 11 passed in v0.2.1 M5 baseline rerun | Covered |
| AgentOS decision request fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | host decision request fixture covered with JSON object response format | Covered |
| AgentOS provider error projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | provider error projection fixture covered without secret leakage | Covered |
| AgentOS fallback event projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | fallback event projection fixture covered for host event sink input | Covered |
| AgentOS runtime config projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | runtime config projection fixture validates with host route shape | Covered |
| AgentOS bridge request/response/error/event/config projection | AgentOS host | `cargo test -p agentos-llm-bridge -q` | M5 validation rerun passed after host bridge updates | Covered |
| AgentOS provider main path wiring | AgentOS host | `cargo test -p agentos-provider --test taiyi_bridge_factory -q` | M5 validation rerun passed: 3 tests | Covered |
| zen-agent tool-call request/response fixtures | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | tool-call request and response fixtures deserialize to shared contracts | Covered |
| zen-agent provider error projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | provider error projection fixture covered without operator secret leakage | Covered |
| zen-agent runtime config projection fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | runtime config projection fixture validates with tool-calling capability | Covered |
| zen-agent bridge request/response/tool/error/event/config projection | zen-agent host | `cargo test -p zen-agent-llm-bridge -q` | M5 validation rerun passed after host bridge updates | Covered |
| zen-agent service rollback wiring | zen-agent host | `cargo test -p zen-agent-service -q` | M5 validation rerun passed; rollback flag wiring remains in `ZEN_AGENT_LLM_PROVIDER_IMPL` | Covered |
| zen-agent adapter parity | zen-agent host | `cargo test -p zen-agent-adapters --test openai_compatible_chat_model_smoke -q`; `cargo test -p zen-agent-adapters --test anthropic_compatible_chat_model_smoke -q` | M5 validation rerun passed: 7 OpenAI tests and 6 Anthropic tests | Covered |
| zen-agent app workflow parity | zen-agent host | `cargo test -p zen-agent-app --test mcp_operator_workflow_smoke -q` | M5 validation rerun passed: 5 workflow tests | Covered |
| Optional YAML parser | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --features yaml --test runtime_config_yaml -q` | 1 passed in M4 completion | Covered |
| Workspace release gate | workspace | `cargo test --workspace -q` | M5 validation rerun passed | Covered |
| Host dependency boundary | workspace | `rg -n "agentos|zen-agent|tyagent|ChatModelPort|ModelRunner" crates` | M5 validation rerun passed: no matches | Covered |
| Secret leakage boundary | workspace | `rg -n "api_key|secret|Bearer |x-api-key|sk-" crates docs examples` | M5 validation rerun passed with documented allowlist matches only | Covered |
