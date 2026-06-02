# Taiyi LLM Test Coverage Matrix

> 日期：2026-06-01
> 版本：v0.4 M6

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
| v0.3 zen-agent stream text fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | 14 passed in v0.3 M5 final validation; text delta fixture deserializes to `LlmStreamEvent` | Covered |
| v0.3 zen-agent stream tool-call fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | 14 passed in v0.3 M5 final validation; tool-call delta fixture round-trips assembled arguments | Covered |
| v0.3 zen-agent stream error fixture | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q` | 14 passed in v0.3 M5 final validation; stream error fixture remains bounded and secret-free | Covered |
| zen-agent bridge request/response/tool/error/event/config projection | zen-agent host | `cargo test -p zen-agent-llm-bridge -q` | M5 validation rerun passed after host bridge updates | Covered |
| zen-agent Taiyi stream projection | zen-agent host | `cargo test -p zen-agent-llm-bridge --test stream_projection -q` | 3 passed in v0.3 M5 final validation; covers text, tool-call delta round-trip, and provider error projection | Covered |
| zen-agent fallback `stream_phase` projection | zen-agent host | `cargo test -p zen-agent-llm-bridge -q` | v0.3 M5 final validation passed; `event_projection.rs` covers `stream_phase` payload propagation | Covered |
| zen-agent Taiyi streaming capability metadata | zen-agent host | `cargo test -p zen-agent-llm-bridge --test public_api_smoke -q` | 2 passed in v0.3 M5 final validation; capability metadata reports validated streaming support | Covered |
| zen-agent service rollback wiring | zen-agent host | `cargo test -p zen-agent-service -q` | M5 validation rerun passed; rollback flag wiring remains in `ZEN_AGENT_LLM_PROVIDER_IMPL` | Covered |
| zen-agent adapter parity | zen-agent host | `cargo test -p zen-agent-adapters --test openai_compatible_chat_model_smoke -q`; `cargo test -p zen-agent-adapters --test anthropic_compatible_chat_model_smoke -q` | M5 validation rerun passed: 7 OpenAI tests and 6 Anthropic tests | Covered |
| zen-agent app workflow parity | zen-agent host | `cargo test -p zen-agent-app --test mcp_operator_workflow_smoke -q` | M5 validation rerun passed: 5 workflow tests | Covered |
| Optional YAML parser | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --features yaml --test runtime_config_yaml -q` | 1 passed in M4 completion | Covered |
| v0.4 catalog schema and fixture loading | `taiyi-llm-catalog` | `cargo test -p taiyi-llm-catalog --test catalog_loader -q`; `cargo test -p taiyi-llm-catalog --test catalog_index -q`; `cargo test -p taiyi-llm-catalog --test catalog_validation -q` | v0.4 M6 validation rerun passed: 6 loader tests, 3 index tests, and 10 validation tests passed with no failures | Covered |
| v0.4 catalog secret and forbidden host/governance key boundary | `taiyi-llm-catalog` | `cargo test -p taiyi-llm-catalog --test catalog_secret_scope -q`; `cargo test -p taiyi-llm-catalog --test catalog_validation -q` | v0.4 M6 validation rerun passed: 1 secret-scope test passed and catalog validation still rejects forbidden host/governance keys | Covered |
| v0.4 capability metadata and validation | `taiyi-llm-catalog` | `cargo test -p taiyi-llm-catalog --test capability_validation -q` | v0.4 M6 validation rerun passed: 13 capability validation tests | Covered |
| v0.4 cost metadata and estimation | `taiyi-llm-catalog` | `cargo test -p taiyi-llm-catalog --test cost_estimation -q` | v0.4 M6 validation rerun passed: 6 cost estimation tests | Covered |
| v0.4 route selection helper | `taiyi-llm-catalog` | `cargo test -p taiyi-llm-catalog --test route_selection -q` | v0.4 M6 validation rerun passed: 5 route selection tests | Covered |
| v0.4 host catalog projection compatibility | `taiyi-llm-catalog` | `cargo test -p taiyi-llm-catalog --test host_projection_compatibility -q` | v0.4 M6 validation rerun passed: 3 projection compatibility tests; external host tag-mode tests remain pending in separate release evidence | Covered |
| v0.4 catalog public API smoke | `taiyi-llm-catalog` | `cargo test -p taiyi-llm-catalog --test public_api_smoke -q` | v0.4 M6 validation rerun passed: 2 public API smoke tests | Covered |
| Workspace release gate | workspace | `cargo test --workspace -q` | M5 validation rerun passed | Covered |
| Host dependency boundary | workspace | `rg -n "agentos|zen-agent|tyagent|ChatModelPort|ModelRunner" crates` | M5 validation rerun passed: no matches | Covered |
| v0.3 shared boundary denylist | workspace | `rg -n "agentos|zen-agent|tyagent|ChatModelPort|ModelRunner|ProviderProfile|readiness|trust|TUI" crates` | v0.3 M5 final validation matched only config denylist strings for `trust` and `readiness` | Covered |
| Secret leakage boundary | workspace | `rg -n "api_key|secret|Bearer |x-api-key|sk-" crates docs examples` | M5 validation rerun passed with documented allowlist matches only | Covered |
| AgentOS v0.3 complete-only compatibility | AgentOS host | `cargo test -p agentos-llm-bridge -q`; `cargo test -p agentos-provider --test taiyi_bridge_factory -q` | v0.3 M5 final validation passed: bridge suite passed and provider wiring test passed with 3 tests | Covered |
| AgentOS no-stream scope creep | AgentOS host | `rg -n "LlmStreamEvent|stream\(" crates\agentos-llm-bridge crates\agentos-provider` | v0.3 M5 final validation returned no matches | Covered |
| Host dependency release gate | zen-agent + AgentOS hosts | `rg -n "tag = ""v0\.3\.0""|taiyi-llm" ...`; `git ls-remote --tags https://github.com/ddxsoft/taiyi-llm.git` | M6 closure: zen-agent and AgentOS both pin `v0.3.0` with refreshed lockfiles; remote tag exists | Covered |
| Provider option allowlist boundary | `taiyi-llm-config` | `cargo test -p taiyi-llm-config --test runtime_config_smoke -q` | M6 validation accepts provider-wire keys and rejects catalog/cost/host UI keys | Covered |
| Ollama v0.3 scope | `taiyi-llm-adapters` / docs | `cargo test -p taiyi-llm-adapters -q`; `docs/architecture/v0.3/2026-06-01-taiyi-llm-v0.3-ollama-scope.md` | M6 records Ollama as config-addressable only and a known limitation for runtime support | Limited |
| v0.3 release closure | workspace + hosts | `cargo test --workspace -q`; host dependency scans; tag scan; boundary scans | M6 release closure records shared and host evidence with release gates closed | Covered |
| v0.3 rollback boundary | docs | `docs/architecture/v0.3/2026-06-01-taiyi-llm-v0.3-rollback-boundary.md` | Hosts can pin `v0.2.x` or disable streaming path while preserving host-owned rollback wiring | Covered |
| v0.4 release closure | workspace + docs | `cargo test --workspace -q`; boundary scans; secret scans; `docs/architecture/v0.4/2026-06-02-taiyi-llm-v0.4-release-closure.md` | v0.4 M6 validation rerun passed for shared workspace tests and scans; remote `v0.4.0` tag verification and host tag-mode validation remain pending because the configured repository URL returned `Repository not found` | Covered |
| v0.4 rollback boundary | docs | `docs/architecture/v0.4/2026-06-02-taiyi-llm-v0.4-rollback-boundary.md` | Hosts can pin `v0.3.x` or disable catalog/cost/route helper call sites while preserving host-owned bridge semantics | Covered |
