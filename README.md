# taiyi-llm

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
cargo test --workspace -q
cargo fmt --all -- --check
```

当前修复说明见 [v0.4.1 发布说明](docs/architecture/v0.4.1/2026-10-25-v0.4.1-release-notes.md)，测试与宿主兼容证据见 [发布验证](docs/operations/v0.4.1-release-validation.md)。

## 版本

当前五个 workspace 包版本统一为 `0.4.1`，本分支为待发布修复版本。正式发布后，宿主使用对应 Git tag 与 `Cargo.lock` 固定依赖。显式声明 `version = "0.1"` 的消费者需一并调整版本约束。

## 运行行为

- OpenAI-compatible 与 Anthropic 使用增量 SSE；消费者丢弃流即可释放请求。已交付任何事件后，可靠性层直接传递错误，避免重放输出。
- `timeout_override_ms` 覆盖本次 HTTP 尝试的总超时；存在 `metadata.cancellation` 表示调用前取消。运行中的取消通过丢弃 future / stream 实现。
- 凭证池的克隆共享轮询状态。工厂通过传入路由的 `credential_pool.next_ref()` 解析本次凭证；凭证失败后可在尝试预算内切换并重建适配器。
- `ManualOnly` 线路抑制持续到 `clear()` 或重建运行时。`AfterTtlMs(t)` 在 `max(t, suppress_ttl_ms)` 后恢复。
- 成本排序要求已计价候选使用同一币种；关闭成本排序时保持调用者顺序。
- 当前 HTTP 适配器支持文本和工具调用。图片请求会返回 `Unsupported`；Ollama 专用适配器、扩展 thinking 等能力留待后续版本。
