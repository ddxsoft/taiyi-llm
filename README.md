# taiyi-llm

[![CI](https://github.com/ddxsoft/taiyi-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/ddxsoft/taiyi-llm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

`taiyi-llm` 是 Taiyi 生态下的共享 LLM provider runtime（Rust workspace）。它为 **AgentOS** 与 **zen-agent** 提供统一的传输契约、HTTP adapter、凭证池与 fallback/retry，**不**替代宿主侧的 `ModelRunner` / `ChatModelPort`。

## Crates

| Crate | 说明 |
| --- | --- |
| `taiyi-llm-core` | `LlmDriver`、`LlmRequest`/`LlmResponse`、`LlmError`、stream 事件 |
| `taiyi-llm-adapters` | OpenAI-compatible、Anthropic、Static 等 wire 映射 |
| `taiyi-llm-reliable` | `ReliableLlmDriver`、凭证轮换、fallback、suppress |
| `taiyi-llm-config` | runtime 路由/能力/fallback 配置类型 |
| `taiyi-llm-catalog` | 模型目录、能力校验、成本估算和确定性路由排序 |

## 宿主如何接入

- **依赖策略（推荐）**：Git tag + `Cargo.lock`；本机联调用 `[patch]`，见 [宿主依赖与接入指南](docs/operations/host-dependency-and-integration.md)。
- **Bridge 边界**：bridge crate 放在各宿主仓库（`agentos-llm-bridge`、`zen-agent-llm-bridge`），见 [Bridge 边界说明](docs/architecture/v0.1/2026-05-31-taiyi-llm-v0.1-bridge-boundary-notes.md)。
- **契约样例**：`examples/*.json`（AgentOS JSON decision、zen-agent tool call、runtime config 等）。

## v0.2 Host Provider Migration

- [v0.2 design](docs/architecture/v0.2/2026-05-31-taiyi-llm-v0.2-design.md)
- [v0.2 release closure](docs/architecture/v0.2/2026-06-01-taiyi-llm-v0.2-release-closure.md)
- [Host dependency and integration](docs/operations/host-dependency-and-integration.md)
- [v0.2 rollback boundary](docs/architecture/v0.2/2026-06-01-taiyi-llm-v0.2-rollback-boundary.md)

## 开发与验证

```powershell
cargo test --workspace --all-features --locked
cargo clippy --workspace --all-targets --all-features -- -D warnings -A clippy::result_large_err
cargo fmt --all -- --check
```

变更历史见 [CHANGELOG.md](CHANGELOG.md)。

## 版本

当前五个 workspace 包版本统一为 `0.4.8`（前序正式发布为 [`v0.4.7`](https://github.com/ddxsoft/taiyi-llm/releases/tag/v0.4.7)）。`v0.4.8` 交付共享 HTTP 连接池、逐 chunk 流式空闲超时、OpenAI-compatible 兼容与推理输出、双适配器多模态图片输入、指数抖动退避、半开单探针恢复及配置同步，见 [v0.4.8 设计方案](docs/architecture/v0.4.8/2026-12-31-taiyi-llm-v0.4.8-design.md) 与 [开发里程碑](docs/architecture/v0.4.8/2026-12-31-taiyi-llm-v0.4.8-development-milestones.md)。用法见 [宿主接入指南](docs/operations/host-dependency-and-integration.md)。

## 运行行为

- 并发准入默认关闭；`builder.max_concurrent_requests(8)` 显式设置同一 driver 的完整调用上限。complete 与首次 poll 的 stream 共享容量，满额立即返回本地 `ProviderOverloaded`，不发送 HTTP、不重试或 fallback。退避、sink 等待和流式消费暂停仍占名额；成功、终止错误、MessageEnd、EOF、总时限或 drop 释放。独立 build 不共享上限，不提供排队或进程全局配额。
- OpenAI-compatible 与 Anthropic 使用增量 SSE；消费者丢弃流即可释放请求。已交付任何事件后，可靠性层直接传递错误，避免重放输出。
- `timeout_override_ms` 覆盖本次 HTTP 尝试的总超时（若适配器显式启用了 `with_stream_idle_timeout_ms`，流式路径下该字段仅约束响应头建立时间，帧间等待由空闲超时约束）；存在 `metadata.cancellation` 表示调用前取消。运行中的取消通过丢弃 future / stream 实现。
- `metadata.total_timeout_ms` 可选，默认 `None`。通过 `ReliableLlmDriver` 调用时，`Some(60_000)` 为工厂、重试、退避、凭证轮换、fallback、sink 和流式消费共用 60 秒预算。合法范围是 `1..=4_294_967_295` 毫秒，非法值返回 `Unsupported`；原始 adapters 不执行该字段。
- 总时限从 future / stream 首次 poll 起算，截止优先于同刻结果；耗尽时返回 `DeadlineExceeded { timeout_ms }`，结束调用，不新增路由健康故障。单次 HTTP timeout 的含义和数值保留。
- 启用总时限的流交付 `MessageEnd` 后立即释放；超时只交付一次错误，随后为 `None`。消费暂停计入预算，未 poll 的流不提前计时；无人消费时下次 poll 或 drop 才释放。计时为异步协作式机制，不能强制打断不让出执行权的同步代码。
- 凭证池的克隆共享轮询状态。工厂通过传入路由的 `credential_pool.next_ref()` 解析本次凭证；凭证失败后可在尝试预算内切换并重建适配器。
- 凭证冷却默认关闭；调用 `builder.credential_cooldown(CredentialCooldownPolicy::default())` 显式启用。已固定的 Env / InlineSecret 遇到结构化限流或认证拒绝，分别默认冷却 30 秒 / 60 秒；更长 Retry-After 延长限流冷却。状态在同一个 driver 的请求间共享，按路由隔离，到期恢复候选资格。
- 所有凭证冷却时直接尝试后继路由，不等待或写入路由抑制。没有真实错误可返回时，使用现有 RateLimited 错误携带本路由剩余冷却快照，status 为 None；任意流事件交付后的凭证故障只更新状态并返回错误，不重放。
- `ManualOnly` 线路抑制持续到 `clear()` 或重建运行时。`AfterTtlMs(t)` 在 `max(t, suppress_ttl_ms)` 后恢复。
- 上下文超限、格式不匹配等请求级错误可按现有策略 fallback，但不写入共享路由抑制，后续请求仍可尝试原路由。
- 结构化 `Retry-After` 不超过 `max_backoff_ms` 时，与本地退避取较大值等待；超过上限则只跳过本请求的该路由，无后继时保留原错误。同路由换凭证也遵守等待。默认上限仍为 100 ms；启用凭证冷却不会绕过该限制。
- 默认 fallback sink 不保存事件历史；需要记录时显式注入 `event_sink(...)`。`RecordingFallbackEventSink` 完整保存历史，适合测试和有限诊断，长期保留策略由宿主负责。
- HTTP 默认累计响应预算仍为 1 MiB；长流须按宿主输出预算显式配置。`timeout_override_ms` 仍是单次尝试超时。
- 成本排序要求已计价候选使用同一币种（允许 `0` 微单位定价以支持本地/免费模型）；关闭成本排序时保持调用者顺序。
- HTTP 适配器支持通过 `SharedHttpClient` + `with_http_client(...)` 跨调用/凭证轮换复用连接池，并可通过 `with_stream_idle_timeout_ms(...)` 为 SSE 流设置逐 chunk 空闲超时（不误杀健康长流）。
- `ReliableLlmDriverBuilder` 支持可选 `.backoff_strategy(BackoffStrategy::ExponentialWithJitter { .. })` 与 `.half_open_probe(true)` 单探针恢复，默认均关闭以保持完全向后兼容。
- 当前 HTTP 适配器支持文本、工具调用（Anthropic 自动合并连续 `Tool` 消息为单条 `user` `tool_result` 消息）、思考输出（OpenAI-compatible `reasoning_content`/`reasoning` 与 Anthropic `thinking` 块）以及 `User`（及 Anthropic `Tool`）合法图片输入（受 `ImageInputPolicy` MIME 白名单、URL 协议与字节上限约束；`system` 图、非法 MIME、`file://` 与 Anthropic `JsonObject` 均显式返回 `Unsupported`）。Ollama 专用适配器留待后续版本。

## 许可证

本项目采用 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双重许可。
