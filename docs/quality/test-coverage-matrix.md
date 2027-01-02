# Taiyi LLM Test Coverage Matrix

> 更新：2027-01-02
> 当前版本：`v0.5.1` 候选就绪（工作区 **423 通过、0 失败、0 忽略**，`taiyi-llm-observe --no-default-features` **11 通过**，`taiyi-llm-config` 默认 feature **47 通过**）；下方旧版本条目为历史证据。

## v0.5.1 回归覆盖

| 能力 | 验证 | 结果 |
| --- | --- | --- |
| 适配器脱敏对齐、Gemini/Responses 错误分类、`sse::Parser::on_eof` 与媒体防 OOM/MIME 一致性 | adapters `provider_error_classification`、`sse` 与 `media` 单元测试（`x-goog-api-key`/`?key=`/截断 JSON `password` 幂等脱敏、CRLF/EOF flush、MIME 不一致与累计预算预检拒绝） | 通过 |
| 原生 OpenAI Responses API 非流式与 SSE 流式适配 | adapters `openai_responses_driver_smoke`（7 项）与 `openai_responses_streaming`（5 项：推理摘要、多工具分片/无分片/空参数防重复、`JsonObject`/`JsonSchema` + `verbosity`、`incomplete`/`refusal`/`failed`/`cancelled`、空闲超时、截断 EOF） | 通过 |
| 原生 Google Gemini API 非流式与 SSE 流式适配 | adapters `gemini` 单元测试、`gemini_driver_smoke`（7 项）与 `gemini_streaming`（4 项：`x-goog-api-key` 头鉴权零 URL 密钥、模型路径防注入、多轮 `Tool` 合并与无冲突 `gemini_call_{n}`、`thoughtsTokenCount` 归一化、尾包 `usageMetadata`、`FINISH_REASON_UNSPECIFIED` 截断拦截） | 通过 |
| `config` / `catalog` 枚举扩展与示例目录对齐 | config `runtime_config_smoke`（默认 feature JSON 6 变体 + 别名）、`runtime_config_yaml`；catalog `catalog_loader`、`route_selection`、`catalog_secret_scope`（双新 fixture + `x-goog-api-key` 守卫） | 通过 |
| 双新适配器 × `reliable` × `observe` × `catalog` × `eval` 端到端闭环 | eval `native_adapters_e2e_verification`（3 项：Responses `JsonSchema` + 细分计费 `21375` + 中途 drop 1:1 取消；Gemini 429 重试脱敏 + 归一化计费 `21560` + 流式工具评分；`EvalRunner` 共享数据集对比） | 通过 |

工作区 **423 通过、0 失败、0 忽略**（core 22、adapters 138、observe 12、reliable 116、config 51、catalog 61、eval 23），`taiyi-llm-observe --no-default-features` **11 通过**，`taiyi-llm-config` 默认 feature **47 通过**；`cargo fmt --all -- --check`、`cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`（零豁免）与 `crates/*/src/*.rs` 宿主边界扫描（0 命中）全通过。

## v0.5.0 回归覆盖

| 能力 | 验证 | 结果 |
| --- | --- | --- |
| `LlmError::Provider(Box<LlmProviderError>)` 与 `core` 契约演进 | core `core_error_contract`、`core_request_contract`、`core_response_contract`、`core_stream_contract`、`public_api_smoke`（`size_of::<LlmError>() <= 40`、1 跳 `source()`、旧 JSON 兼容） | 通过 |
| 双适配器结构化输出/采样与 Anthropic 流式 usage 合并 | adapters `structured_output_and_sampling`、`openai_compatible_streaming`、`anthropic_streaming`（缓存 token 归一化、`stop_reason: null` 保护、`seed <= i64::MAX`） | 通过 |
| `catalog` 细分定价、新能力与 `CatalogCostEstimator` | catalog `cost_estimation`、`capability_validation`、`route_selection`（`u128` 拆分计价、5 项价格币种一致性、0 价与饱和边界） | 通过 |
| `config` 切换 `serde_yaml_ng 0.10` | config `runtime_config_yaml`（移除 `parse_runtime_config_yaml`、错误仅报行列号不回显敏感值） | 通过 |
| `taiyi-llm-observe` 契约、脱敏、有界与无 `tracing` 构建 | observe `event_contract_and_jsonl`、`secret_and_bounding_invariants`、`sinks_and_modes`（`--all-features` 12 通过 / `--no-default-features` 11 通过） | 通过 |
| `reliable` 全生命周期观测与流取消 1:1 终局追踪 | reliable `execution_observability`（14 项暂停时钟测试：11 种事件、准入/超时/冷却/半开/drop 取消、`RequiredAudit`、零开销） | 通过 |
| `taiyi-llm-eval` 数据集、Scorer、`EvalRunner`、`ReplayAnalyzer` | eval `dataset_and_scorers`、`report_and_replay`、`benchmark_end_to_end`（Kuhn 二分图匹配、Wilson 95% CI、精确分位数、预算熔断、回放 100% 一致） | 通过 |
| 双宿主风格 `wiremock` 端到端闭环验证 | eval `host_style_bridge_verification`（JSON Schema 决策 + `BoundedChannelEventSink` + 成本回放；Anthropic SSE 缓存归一化 + 流取消 + 成本路由对比） | 通过 |

工作区 **376 通过、0 失败、0 忽略**（core 22、adapters 98、observe 12、reliable 116、config 49、catalog 59、eval 20），`taiyi-llm-observe --no-default-features` **11 通过**；`cargo fmt --all -- --check`、`cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`（零豁免）与 `crates/*/src/*.rs` 宿主边界扫描（0 命中）全通过。

## v0.4.8 回归覆盖

| 能力 | 验证 | 结果 |
| --- | --- | --- |
| `SharedHttpClient` 连接池复用与 `stream_idle_timeout_ms` | adapters `runtime_hardening`（Keep-Alive `accept_count == 1`、卡死流超时与健康长流不中断） | 通过 |
| OpenAI-compatible 兼容与推理输出 | adapters `openai_compatible_driver_smoke` & `openai_compatible_streaming`（空 `tool_calls` 省略、`include_stream_usage(false)`、`reasoning_content`/`reasoning` 映射） | 通过 |
| 双适配器多模态 `Image` 输入与安全边界 | adapters `multimodal_image` & `runtime_hardening`（OpenAI/Anthropic `Bytes` base64 与 `Url` 映射；拒绝 `system`/`Assistant`/OpenAI `Tool`、非法 MIME、`file://` 与超限字节） | 通过 |
| 指数退避 + 抖动、半开单探针恢复、JSON `diagnostic_code` | reliable `backoff_strategy`、`half_open_probe`、`fallback_event_sink_smoke`（暂停时钟分布、并发单探针、drop 自动解锁、OpenAI/Anthropic 错误码提取） | 通过 |
| 配置同步与解耦 YAML 解析 | config `runtime_config_smoke` & `runtime_config_yaml`（v0.4.4–v0.4.8 可选字段校验与 `parse_runtime_config_yaml_checked`） | 通过 |

工作区 **308 通过、0 失败、0 忽略**（adapters 88、catalog 52、config 48、core 18、reliable 102），`cargo fmt --all -- --check` 与 `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings -A clippy::result_large_err` 全通过。

## v0.4.7 回归覆盖

| 能力 | 验证 | 结果 |
| --- | --- | --- |
| OpenAI 流式尾部 `Usage` 顺序与 `ToolCallEnd` 闭合 | adapters `openai_compatible_streaming`（`Usage` 位于 `MessageEnd` 前、`length` 截断闭合工具调用） | 通过 |
| Anthropic 多 `Tool` 消息合并、`thinking` 块与 `JsonObject` 显式拒绝 | adapters `anthropic_driver_smoke` & `anthropic_streaming` | 通过 |
| 错误分类状态码优先与带引号 Bearer/多前缀脱敏 | adapters `provider_error_classification` | 通过 |
| Catalog 生产 loader 路径隔离与 0 成本模型校验 | catalog `catalog_loader` & `catalog_validation` | 通过 |

工作区 **286 通过、0 失败、0 忽略**。

## v0.4.4 回归覆盖

| 能力 | 验证 | 结果 |
| --- | --- | --- |
| 默认关闭、旧 JSON、新错误形状 | core_request_contract / core_error_contract，config bridge fixtures | None 保持旧 JSON 输出；显式预算可往返；DeadlineExceeded 独立序列化 |
| complete 全请求预算 | reliable request_deadline，暂停时钟的工厂/请求/重试/fallback/Retry-After/轮换矩阵 | 一次 deadline 累计，不重置；内部 HTTP timeout 保留，总预算不下传 |
| 非法值、取消、同刻优先与内部终止错误 | 同一测试文件的默认/边界矩阵 | 0/极大值拒绝，预取消优先；截止优先；内部 DeadlineExceeded 不触发故障处理 |
| sink 等待和资源释放 | 慢 sink、活跃 guard、drop 后继续 advance | 挂起任务受预算约束；终止或主动 drop 清零，不再尝试 |
| 流首事件前后、消费暂停与终局 | MessageStart/Usage/文本/thinking/各工具事件、延迟首次消费、MessageEnd 与 fallback | 首次 poll 起算；已输出不重放；终止错误一次；完成即释放 |
| 宿主源码兼容 | 两个候选副本，字段/错误迁移补丁、新增投影测试及输入哈希 | AgentOS 41+7、zen-agent 53+21 全通过；原宿主未改，正式 Git 接入待发布后进行 |

工作区 **239 通过、0 失败、0 忽略**，宿主候选 **122 通过**；实际命令、静态检查、环境和范围见 [v0.4.4 发布验证](../operations/v0.4.4-release-validation.md)。

## v0.4.3 回归覆盖

| 能力 | 验证 | 结果 |
| --- | --- | --- |
| 请求错误与共享抑制分离 | reliable `runtime_hardening` 的请求错误和健康故障矩阵，覆盖 complete / stream / 工厂错误 | 请求错误不影响后续主路由；认证等故障保留 ManualOnly / TTL 语义 |
| Retry-After、轮换与取消边界 | reliable `runtime_hardening` 暂停时钟、实际凭证日志及 `reliable_streaming` | 较大有效提示参与等待；超限不轮换、不共享抑制；预算耗尽、原错误返回、丢弃与 MessageStart / Usage 后不重放均有覆盖 |
| 默认 sink 与显式注入 | 无状态默认类型源码审查及 `fallback_event_sink_smoke` | 默认无历史集合或后台任务；显式记录、脱敏、顺序和失败容忍保持兼容 |

本轮工作区准入、实际通过数和宿主验证见 [v0.4.3 发布验证](../operations/v0.4.3-release-validation.md)。

## v0.4.1 回归覆盖

| 能力 | 验证 | 结果 |
| --- | --- | --- |
| 增量网络流、UTF-8、CRLF、多行 SSE、心跳与未知事件 | adapters `runtime_hardening` 的 TCP 分段与门控服务端 | 首事件在最终帧前交付；终止标记无需等 EOF |
| adapter 资源释放、截断与已知事件格式错误 | 同上，真实 HTTP 流与断连观察 | 丢弃流释放连接；截断返回 Transient，格式错误返回 SchemaMismatch |
| 取消、图片、双向超时覆盖、工具参数与安全诊断 | adapters `runtime_hardening` 和既有 provider tests | 拒绝预取消/图片；缩短及延长超时；配置与解析 source 脱敏 |
| 真实凭证选择、普通重试保留凭证 | reliable `runtime_hardening` | 工厂实际解析 A/B 引用；认证与限流切换，瞬时重试保留 |
| reliable 流交付、丢弃、早期重试和部分失败 | 同上及 `reliable_streaming` | 无完整流缓存；可见输出后不重放；空流走失败流程 |
| 取消及工厂失败 | reliable `runtime_hardening` | 取消不切换、不记录失败、不抑制；AuthMissing 工厂错误可 fallback |
| 工厂与池状态共享、零次尝试、恢复策略 | reliable `runtime_hardening` | 克隆共享发行状态；跨 complete/stream 工厂状态保留；ManualOnly/TTL 生效 |
| 成本排序与无效配置 | catalog `route_selection`、config `runtime_config_smoke` | 拒绝混合币种排序；显式顺序保留；拒绝零次尝试 |
| 独立审查 | 设计对照、代码阅读、独立工厂探针 | 发现的 P2 工厂克隆回归已修复并补回归；无剩余重要问题 |

历史 v0.4.1 全量、宿主快照测试与静态检查的具体次数、限制见 [v0.4.1 发布验证](../operations/v0.4.1-release-validation.md)。

## 历史验证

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
