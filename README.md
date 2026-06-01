# taiyi-llm

`taiyi-llm` 是 Taiyi 生态下的共享 LLM provider runtime（Rust workspace）。它为 **AgentOS** 与 **zen-agent** 提供统一的传输契约、HTTP adapter、凭证池与 fallback/retry，**不**替代宿主侧的 `ModelRunner` / `ChatModelPort`。

## Crates

| Crate | 说明 |
| --- | --- |
| `taiyi-llm-core` | `LlmDriver`、`LlmRequest`/`LlmResponse`、`LlmError`、stream 事件 |
| `taiyi-llm-adapters` | OpenAI-compatible、Anthropic、Static 等 wire 映射 |
| `taiyi-llm-reliable` | `ReliableLlmDriver`、凭证轮换、fallback、suppress |
| `taiyi-llm-config` | runtime 路由/能力/fallback 配置类型 |
| `taiyi-llm-catalog` | v0.1 占位，后续模型元数据 |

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
```

架构与里程碑见 `docs/architecture/v0.1/` 与 `docs/architecture/v0.2/`。

## 版本

当前 workspace 包版本为 `0.1.0`。宿主应 pin **Git tag**（例如 `v0.1.0`），不要长期依赖 `branch = "main"`。
