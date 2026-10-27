# 宿主依赖与接入指南（taiyi-llm v0.4.6）

> 更新：2026-10-27
>
> 状态：v0.4.6 Git tag 与 GitHub Release 已发布；两个原宿主已完成 v0.4.6 正式 Git 依赖升级。各仓库推送状态见正式验证；v0.4.5 能力累计包含在 v0.4.6，未单独打 tag
> 适用：AgentOS（`agentos-llm-bridge`）、zen-agent（`zen-agent-llm-bridge`）

## v0.4.6 接入注意事项

并发准入默认关闭，不增加配置文件字段。由宿主在组装可靠 driver 时显式设置完整调用上限：

```rust
let driver = ReliableLlmDriverBuilder::new(factory)
    .routes(routes)
    .max_concurrent_requests(8)
    .build()?;
```

`8` 仅为示例。合法范围为 `1..=tokio::sync::Semaphore::MAX_PERMITS`，0 或超范围在 build 时返回 `Unsupported`；重复设置取最后一次值。省略方法即不限制。与凭证冷却可独立或同时启用，不改变原 HTTP timeout 和可选总时限。

复用同一个 driver 才能共享上限。complete、已开始消费的 stream 和内部 runtime 克隆共用容量；独立 build 的限制互不影响，即使使用相同 factory、route 或凭证。“进程内”不代表进程全局限制，不要每次请求重新 build。AgentOS 在 `runner.rs::build_taiyi_model_runner_for_profile`、zen-agent 在 `model.rs::from_runtime_projection_with_timeout` 的原 builder 处设置即可。

每个完整调用只占一个名额，涵盖工厂、sink、重试、退避 / Retry-After、凭证轮换和 fallback。满额时立即返回现有 `LlmError::Provider` / `ProviderOverloaded`，`provider_id`、`model`、`status`、`retry_after_ms`、`source` 均为空，body 固定为 `concurrency_limit_reached`。该拒绝发生在路由执行之外，不发送 HTTP、不推进凭证游标、不冷却、不抑制、不记录 fallback 事件，也不在本次调用中自动重试。宿主若已有外层重试，其节奏仍由宿主负责。

stream 首次 poll 才准入，消费暂停仍占名额。启用时，MessageEnd / 错误 / EOF 会在返回终止结果前先释放上游再归还名额，随后为 None；无需再 poll EOF。complete 结束、future / stream 被 drop 或外层总时限到期也会释放。消费者既不 poll 也不 drop 时仍占名额，没有后台清理。预取消、非法总时限和截止同刻优先规则保留；真实故障已产生的冷却不回滚，任何可见事件后仍不重放。

现有错误投影保持：AgentOS 为 `Transient`，zen-agent 为 `http_error`，两者 HTTP 状态和 retry_after_ms 为空。本版不增加排队、凭证级调度、全局 registry 或 RPM / TPM。

**v0.4.3 → v0.4.6 累计迁移：** 正式 v0.4.6 tag 发布后统一升级五包 Git 来源和 lockfile，并应用 v0.4.4 的 `total_timeout_ms: None` 与 `DeadlineExceeded` 映射迁移。v0.4.5 冷却、v0.4.6 准入均默认关闭，升级依赖不会自动启用；不改变宿主 timeout 的原含义。

两个普通副本的默认关闭 / 显式开启检查见 [v0.4.6 候选验证](v0.4.6-release-validation.md)。正式发布后，两个原宿主均已完成累计迁移和五包 Git 依赖升级，正式 Git 模式相关 122 项通过，见 [正式发布与宿主升级验证](v0.4.6-host-upgrade-validation.md)。原宿主的冷却与并发准入仍保持默认关闭。

## v0.4.5 接入注意事项

v0.4.5 未独立发布，以下冷却能力已累计随正式 v0.4.6 交付。

凭证冷却是增加的可选能力，默认关闭，不新增配置文件字段。由宿主在组装可靠 driver 时显式启用：

```rust
use taiyi_llm_reliable::{CredentialCooldownPolicy, ReliableLlmDriverBuilder};

let driver = ReliableLlmDriverBuilder::new(factory)
    .routes(routes)
    .credential_cooldown(CredentialCooldownPolicy {
        rate_limit_cooldown_ms: 30_000,
        auth_rejected_cooldown_ms: 60_000,
    })
    .build()?;
```

两个时长各允许 `1..=4_294_967_295` 毫秒，非法 policy 在 build 时返回 `Unsupported`。默认 policy 即上例。只对已固定的 Env / InlineSecret 的结构化 `RateLimited` / `AuthRejected` 冷却；限流时长取配置与有效 Retry-After 的较大值，保留完整 u64 提示。缺凭证、None、瞬时错误或本地取消 / 总时限沿用原语义。

复用同一个 driver 才能保留请求之间的冷却。内部请求克隆共享状态；独立 build 和不同路由位置互不影响，即使 provider/model、route_id 或 CredentialRef 相同。同一路由中相等的 ref 共享冷却。状态容量固定，不增加 secret 索引或持久化。不要为每个请求重新 build，也不需要为此增加全局 registry。

工厂继续从传入路由的单元素 `credential_pool` 解析本次凭证，不缓存上一轮 key。AgentOS 的 `build_taiyi_model_runner_for_profile` 与 zen-agent 的 `from_runtime_projection_with_timeout` 均持有可复用的 `Arc<dyn LlmDriver>`，只需在原 builder 处显式启用。候选验证副本覆盖显式开启；原宿主正式升级后仍默认关闭。

全冷却时跳过本次路由，不调用工厂、不消耗尝试次数、不新增 RouteFailed 或路由抑制，继续 fallback。若有真实失败，优先返回最后一个真实错误；否则使用既有 `LlmError::Provider` / `RateLimited`，内外 `retry_after_ms` 为一个被跳过路由的最早剩余冷却快照，`status=None`、固定 body `credential_cooldown_active`。这不是实际 HTTP 429，也不是全部路由最终恢复时间的承诺。

同路由轮换仍受 `max_attempts_per_route`、Retry-After / `max_backoff_ms` 和可选总时限约束。任何流事件交付后只同步记录符合条件的冷却并返回原错误，保持不重放。成功不清除其他并发请求新写入的冷却；准入前复查候选，但不会取消已开始的请求，也不提供并发限额或单探针恢复。

**v0.4.3 → v0.4.5 累计迁移：** 正式 tag 发布后统一升级五包 Git tag / lockfile，并应用下面 v0.4.4 的 `total_timeout_ms: None` 与 `DeadlineExceeded` 映射迁移。冷却本身无需再次调整 metadata、错误枚举或事件字面量；启用是独立的宿主组装选择。保留原宿主 timeout 默认含义，不自动启用总时限或冷却。

冷却的发布前副本证据见 [v0.4.5 候选验证](v0.4.5-release-validation.md)。原宿主的实际正式 Git 来源升级随 v0.4.6 完成，见 [正式验证](v0.4.6-host-upgrade-validation.md)。

## v0.4.4 接入注意事项

`LlmRequestMetadata` 新增 `total_timeout_ms: Option<u64>`，`LlmError` 新增 `DeadlineExceeded { timeout_ms: u64 }`。这是 Rust 源码迁移：完整 metadata 字面量必须补字段，穷尽错误匹配必须补分支。旧请求 JSON 可继续读取，`None` 不改变旧 JSON 输出。

宿主最小兼容迁移先填 `total_timeout_ms: None`，保留既有单次 `timeout_override_ms`，不把宿主原 timeout 默认值重新解释为总时限。AgentOS bridge 的 `src/project.rs` 和 zen-agent bridge 的 `src/project.rs`、`tests/factory_smoke.rs` 都有需补齐的字面量。

两个 bridge 的 `src/error.rs` 需适配新终止错误：AgentOS 映射现有 `NonRetryable`，`status` / `retry_after_ms` 均为 `None`；zen-agent 映射现有 `timeout` 分类。文本只包含固定说明及配置毫秒值，继续遵守宿主有界诊断规则。zen-agent 的 `src/stream.rs` 已有错误兜底，无需增加事件契约。

调用方显式启用示例：

```rust
request.metadata.total_timeout_ms = Some(60_000);
let response = reliable_driver.complete(request).await;
```

总时限只由 `ReliableLlmDriver` 执行，即使只有一条 route，也要通过可靠层。允许值为 `1..=4_294_967_295` 毫秒；非法值首次执行时返回 `Unsupported`，不调用工厂。预取消优先返回 `Cancelled`。

同一预算覆盖工厂、重试、退避/Retry-After、轮换、fallback、sink 和整个流。起算点为首次 poll，消费间隔计入预算；到期后返回独立 `DeadlineExceeded`，不再重试或 fallback，也不因本地时限新增健康故障。此前的真实 provider 故障状态不回滚。

启用总时限的流在 `MessageEnd` 后立即释放，之后不会追加超时。消费停止时没有后台任务主动关闭请求，下次 poll 或 drop 才释放；同步阻塞代码没有硬实时中断保证。单次 HTTP timeout 原义保留。

v0.4.4 阶段的候选与发布状态见 [v0.4.4 发布验证](v0.4.4-release-validation.md)。两个原宿主现已在正式 v0.4.6 Git 模式完成上述累计桥接迁移和回归，见 [正式验证](v0.4.6-host-upgrade-validation.md)。

## v0.4.3 接入注意事项

- v0.4.3 远端 tag 已核验，两个宿主的五包版本和 lockfile 均锁定至 `b2b11649b2fe7ca8d16f18122f647564ceadc4d1`。正式升级与 120 项相关测试结果见 [宿主升级验证](v0.4.3-host-upgrade-validation.md)，发布前本地候选证据见 [发布验证](v0.4.3-release-validation.md)。
- 请求级错误仍可按配置 fallback，但不再抑制后续请求的原路由。
- 仍有重试或凭证轮换机会时，`Retry-After` 不超过 `max_backoff_ms` 则按提示与本地退避的较大值等待；超过上限则本请求跳过该 route，无后继时返回原错误。
- `max_backoff_ms` 默认仍为 100 ms。需要等待更久的宿主应显式调高现有值；同路由换凭证也遵守提示。
- 此版本没有逐凭证健康或跨请求 cooldown；`ManualOnly` / `AfterTtlMs` 的原有健康故障恢复语义保留。
- 默认不保存 fallback 事件；需要记录时显式调用 `builder.event_sink(...)`。公开 recording sink 仍完整保存历史，须控制其生命周期。
- `timeout_override_ms` 仍只覆盖单次 HTTP 尝试。
- v0.4.2 的 1 MiB 累计响应限制仍生效；长流应显式设置受管字节预算。
- patch 的 Git source 必须与宿主依赖一致：`https://github.com/ddxsoft/taiyi-llm.git`。只有宿主依赖的版本条件接受 0.4.3 时才会选用该 patch；旧约束需要在验证副本中改用 path。
- AgentOS 已同步迁移重试次数测试：用无等待提示的瞬时故障核验次数，保留原断言；带正数提示且等待上限为 0 的限流错误会直接 fallback。迁移前失败与迁移后通过的正式 Git 模式证据见宿主升级验证。

## 1. 依赖策略（团队默认）

| 场景 | 方式 | 是否提交 Git |
| --- | --- | --- |
| CI / 生产 / 日常开发默认 | **Git tag** + `Cargo.lock` pin commit | 是（`Cargo.toml` + lockfile） |
| 本机同时改 `taiyi-llm` 与宿主 | **`[patch]`** 覆盖为 path | 否（仅个人/本机 `.cargo/config.toml`） |
| 多消费者 + 合规发版（未来） | 私有 registry | 待定 |

原则：

- **禁止**在宿主 `Cargo.toml` 长期写 `branch = "main"`。
- 两个宿主**可以** pin 不同 tag（例如 zen 已升 `v0.2.0`，AgentOS 仍 `v0.1.x`）。
- `taiyi-llm` **不**依赖 AgentOS / zen-agent；bridge 在宿主 repo。

### 1.1 Git 源 URL

当前实际 Git source 如下（与仓库 origin 对应，repository 元数据使用同一仓库地址）：

```text
https://github.com/ddxsoft/taiyi-llm.git
```

打 tag 示例（在 `taiyi-llm` 仓库维护者执行）：

```powershell
git tag -a v0.2.0 -m "taiyi-llm v0.2.0 host provider migration"
git push origin v0.2.0
```

Tag 命名：`v{major}.{minor}.{patch}`，与 crate version 对齐。

### 1.2 v0.3 release gate

`v0.3` 和 `v0.2.x` 的关键区别是：host release mode 不允许长期停留在 path dependencies。`zen-agent` 和 AgentOS 只有在以下条件同时满足后，才能把 `v0.3` 记作 release-ready：

- 远程仓库已存在 `v0.3.0` git tag。
- 宿主根 `Cargo.toml` 提交的是 `tag = "v0.3.0"`。
- `Cargo.lock` 已刷新到对应 git commit。

如果 `v0.3.0` tag 还不存在，宿主可以继续本机联调，但不能把 path dependency 状态当成正式发布模式。

## 2. 宿主 workspace 依赖（提交到 Git）

在宿主根 `Cargo.toml` 的 `[workspace.dependencies]` 中集中声明（完整片段见 `docs/operations/templates/host-workspace-dependencies.toml.example`）：

```toml
taiyi-llm-core = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.2.0" }
taiyi-llm-adapters = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.2.0" }
taiyi-llm-reliable = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.2.0" }
taiyi-llm-config = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.2.0" }
```

### 2.1 v0.2.1 hardening tag

`v0.2.1` 在 `v0.2.0` 迁移基线上补齐了：

- OpenAI-compatible JSON mode、tool-call arguments、empty assistant content、usage、finish reason。
- Anthropic tool use/tool result、stop reason、usage、schema mismatch。
- `LlmFailureKind::SchemaMismatch`、`LlmFailureKind::QuotaExceeded`。
- `LlmFallbackEvent.status`、`retry_after_ms`、`diagnostic_code`。
- `LlmProviderConfig.defaults` 与 `LlmProviderRequestDefaults`。

宿主准备升级到 `v0.2.1` 时，默认应提交：

```toml
taiyi-llm-core = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.2.1" }
taiyi-llm-adapters = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.2.1" }
taiyi-llm-reliable = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.2.1" }
taiyi-llm-config = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.2.1" }
```

宿主 bridge 如有 exhaustive match、严格 fixture projection 或事件字段白名单，必须同步处理：

- `SchemaMismatch`
- `QuotaExceeded`
- fallback event `status`
- fallback event `retry_after_ms`
- fallback event `diagnostic_code`
- provider config `defaults`

bridge crate 的 `Cargo.toml`：

```toml
[dependencies]
taiyi-llm-core = { workspace = true }
taiyi-llm-reliable = { workspace = true }
taiyi-llm-adapters = { workspace = true }
taiyi-llm-config = { workspace = true }
```

首次接入或 bump tag 后，在宿主仓库执行 `cargo update -p taiyi-llm-core`（或 `cargo build`）以刷新 `Cargo.lock` 中的 git commit。

### 2.2 v0.3 streaming release tag

当 `v0.3.0` tag 创建后，宿主 release-mode 依赖应切换到：

```toml
taiyi-llm-core = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.3.0" }
taiyi-llm-adapters = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.3.0" }
taiyi-llm-reliable = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.3.0" }
taiyi-llm-config = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.3.0" }
```

`v0.3` release closure covers:

- OpenAI-compatible streaming.
- Anthropic streaming.
- reliable `stream_phase` fallback metadata.
- provider option allowlist validation.

`v0.3` does not claim:

- Ollama runtime adapter support.
- model catalog or cost metadata.
- host TUI or profile semantics in the shared repo.

### 2.3 v0.4 catalog/cost release tag

When `v0.4.0` tag is created, host release-mode dependencies should include `taiyi-llm-catalog` in addition to the existing runtime crates:

```toml
taiyi-llm-core = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.4.0" }
taiyi-llm-adapters = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.4.0" }
taiyi-llm-reliable = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.4.0" }
taiyi-llm-config = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.4.0" }
taiyi-llm-catalog = { git = "https://github.com/ddxsoft/taiyi-llm.git", tag = "v0.4.0" }
```

`v0.4` release closure covers:

- Provider/model catalog schema and fixture loading.
- Capability validation.
- Cost metadata and single-request cost estimation.
- Deterministic route selection over caller-provided routes.

`v0.4` does not claim:

- Marketplace, live ranking, policy routing, budgeting, quota governance, or provider account switching.
- Remote credential vault, OAuth, auth gateway, or secret storage.
- Host profile/store/UI/trust/readiness/TUI/persistence ownership.
- Ollama runtime discovery, model pull, or local service state management.

### 2.4 v0.4.1 修复版本迁移

五个包现统一为 `0.4.1`。待发布完成后，把上节的五个 tag 一并调整为 `v0.4.1` 并刷新 lockfile。此前 tag 对应的包版本仍是 `0.1.0`；同时写有 `version = "0.1"` 的依赖需要更新为 `version = "0.4.1"` 或移除额外版本约束。仅指定 Git tag 的现有宿主可保留公开接口与枚举匹配代码。

工厂应使用 `build_driver` 收到的路由解析凭证：`route.credential_pool.as_ref().and_then(CredentialPool::next_ref)`。可靠性层传入包含单个已租用凭证的池，每次重试可重新调用工厂；工厂应依据该次路由构建驱动，避免缓存旧凭证。瞬时失败保留本次凭证，认证拒绝或限流可切换到另一凭证，均受 `max_attempts_per_route` 约束。

默认 `ManualOnly` 现在按配置持续抑制失败线路。需要操作员恢复时，组装时保留传入 `suppress_registry` 的 `Arc<ProfileSuppressRegistry>`，随后调用 `clear(route_id)`；需要自动恢复时显式配置 `revert_after_ttl_ms`，实际等待为它与 `suppress_ttl_ms` 的较大值。

`metadata.cancellation = Some(...)` 是调用前取消声明，不是可变的取消令牌。运行中的取消通过丢弃调用 future 或输出 stream 触发。`timeout_override_ms` 是单次 HTTP 尝试从发送到响应读取完成的总超时；多次重试或 fallback 各自重新计时。

本分支的两个宿主快照使用本地源替换执行测试，原宿主源码与 lockfile 保持原状。正式 tag 模式的升级与测试属于发布后的集成步骤。详细结果见 [v0.4.1 验证记录](v0.4.1-release-validation.md)。

## 3. 本机 path 覆盖（不提交）

推荐目录布局：

```text
taiyi-soft/
├── taiyi-llm/
├── tyagent-os/          # AgentOS
└── zen-agent/
```

复制仓库根目录的 `.cargo/config.toml.example` 为宿主或本机全局 `.cargo/config.toml`，按实际路径调整 `path`。

效果：团队默认仍解析 **Git tag**；本机 `[patch]` 把同一 git 源下的 crate 指到本地 checkout，改共享库即时编译。

## 4. Bridge crate 建议结构

bridge **放在宿主仓库**，不要放进 `taiyi-llm`：

```text
# AgentOS
crates/agentos-llm-bridge/
  src/lib.rs          # ModelRunner impl
  src/project.rs      # ModelRequest <-> LlmRequest
  src/factory.rs      # LlmDriverFactory -> OpenAi/Anthropic/Static
  src/events.rs       # LlmFallbackEventSink -> model_runs

# zen-agent
crates/zen-agent-llm-bridge/
  src/lib.rs          # ChatModelPort impl
  src/project.rs      # ChatCompletionRequest <-> LlmRequest
  src/factory.rs
  src/events.rs       # -> runtime events
  src/stream.rs       # v0.3+ streaming validation，v0.2 不产品化
```

### 4.1 推荐运行时组装

1. 宿主从自有存储**投影** `LlmRuntimeConfig`（AgentOS YAML → config；zen SQLite profile → config）。
2. 宿主实现 `LlmDriverFactory`（按 route 选 adapter + `CredentialPool`）。
3. 用 `ReliableLlmDriverBuilder` 包装为 `Arc<dyn LlmDriver>`，注入宿主 `LlmFallbackEventSink`。
4. bridge 的 Port 方法：`project in` → `driver.complete` / `stream` → `project out`。

配置校验在宿主侧调用 `taiyi_llm_config::validate_runtime_config`，**不要**在 `taiyi-llm` 内读宿主 DB/YAML。

### 4.2 AgentOS 特有（留在 bridge / AgentOS）

- `response_format: json_object` 等 decision 字段
- `LlmResponse` → `ModelResult` 的 **JSON 解析**
- `model_runs` / attempts / events 持久化
- v0.2 只要求非流式 `complete()` 主路径，不必接 stream

### 4.3 zen-agent 特有（留在 bridge / zen-agent）

- `LlmError` → `NormalizedProviderError`（如需 `operator_note`）
- streaming 与 TUI/CLI 增量展示留到 v0.3+
- trust / readiness / profile store 不变，仅启动时投影 config

## 5. 契约测试与 fixtures

`taiyi-llm` 提供稳定 JSON 样例（非 bridge 实现）：

| 文件 | 用途 |
| --- | --- |
| `examples/runtime_config_fixture.json` | runtime 投影形状 |
| `examples/agentos_json_decision_request.json` | AgentOS → `LlmRequest` |
| `examples/agentos_provider_error_projection_fixture.json` | AgentOS provider error projection 输入 |
| `examples/agentos_fallback_event_projection_fixture.json` | AgentOS fallback event sink 投影输入 |
| `examples/agentos_runtime_config_projection_fixture.json` | AgentOS YAML/profile → `LlmRuntimeConfig` 投影形状 |
| `examples/zen_agent_tool_call_request.json` | zen-agent → `LlmRequest` |
| `examples/zen_agent_tool_call_response_fixture.json` | `LlmResponse` → zen-agent tool call result 投影输入 |
| `examples/zen_agent_provider_error_projection_fixture.json` | `LlmError` → zen-agent normalized provider error 投影输入 |
| `examples/zen_agent_runtime_config_projection_fixture.json` | zen-agent ProviderProfile → `LlmRuntimeConfig` 投影形状 |
| `examples/zen_agent_stream_text_events_fixture.json` | zen-agent streaming text delta projection input |
| `examples/zen_agent_stream_tool_call_events_fixture.json` | zen-agent streaming tool-call delta projection input |
| `examples/zen_agent_stream_error_projection_fixture.json` | zen-agent streaming provider error projection input |
| `examples/provider_error_fixture.json` | 错误分类 |
| `examples/fallback_event_fixture.json` | fallback 事件 |

宿主 bridge 集成测试可：

- 从 path 依赖 checkout 读取（开发期 patch），或
- 将 fixture 拷贝进宿主 `tests/fixtures/`（CI 不依赖同级目录）。

参考冒烟：`cargo test -p taiyi-llm-config --test bridge_fixture_smoke -q`。

## 6. 升级与回滚

### 升级 `taiyi-llm`

1. 阅读 `taiyi-llm` release notes / migration（破坏性变更会标 semver）。
2. 宿主 `Cargo.toml` bump `tag = "v0.2.x"`。
3. `cargo update` + 跑 bridge 与 Port 集成测试。
4. 分别合并 AgentOS / zen-agent PR（允许不同步）。

对于 `v0.3`，额外检查：

- 不提交长期 `path = "../../../taiyi-llm/..."` 依赖。
- `zen-agent-llm-bridge` 的 streaming tests 在 `v0.3.0` tag 模式下重跑。
- AgentOS 仍以 `complete()` 路径通过 bridge/provider tests。

对于 `v0.4`，额外检查：

- 宿主依赖从 `v0.4.0` git tag 引入 `taiyi-llm-catalog`，不提交长期 path dependency 作为发布模式。
- 宿主仅投影 catalog provider/model id、capability requirement 和 usage；profile/store/UI/trust/readiness/persistence 仍保持宿主自有。
- 如宿主接入 catalog/cost/route helper，需在 tagged dependency 模式下重跑 bridge 集成测试。

### 回滚

1. 将 `tag` 改回上一已知良好版本（例如 `v0.1.x` 或 `v0.2.0`）。
2. `cargo update` 刷新 lockfile。
3. bridge 代码仍在宿主 repo，通常无需回滚宿主 DB。

详见：

- `docs/architecture/v0.2/2026-06-01-taiyi-llm-v0.2-rollback-boundary.md`
- `docs/architecture/v0.2/2026-06-01-taiyi-llm-v0.2-known-limitations.md`
- `docs/architecture/v0.2.1/2026-06-01-taiyi-llm-v0.2.1-rollback-boundary.md`
- `docs/architecture/v0.2.1/2026-06-01-taiyi-llm-v0.2.1-known-limitations.md`
- `docs/architecture/v0.4/2026-06-02-taiyi-llm-v0.4-rollback-boundary.md`
- `docs/architecture/v0.4/2026-06-02-taiyi-llm-v0.4-known-limitations.md`

## 7. CI 建议（宿主仓库）

```powershell
# 确认 lockfile 中 taiyi-llm git 源与允许 tag 一致（可用脚本或 review checklist）
cargo build --workspace
cargo test -p agentos-llm-bridge -q   # AgentOS
cargo test -p zen-agent-llm-bridge -q # zen-agent
```

可选：在 CI 中 **不要** 使用 `[patch]`，保证与生产一致的可复现构建。

## 8. 明确不做

- 不在 `taiyi-llm` 实现 `ModelRunner` / `ChatModelPort`
- 不把宿主 `Cargo.toml` 默认写成 `path = "../taiyi-llm/..."`
- 不在共享层做 tool 执行、会话审批、TUI、`model_runs` 落盘

## 9. 相关文档

- v0.2 设计：`docs/architecture/v0.2/2026-05-31-taiyi-llm-v0.2-design.md`
- v0.2.1 设计：`docs/architecture/v0.2.1/2026-06-01-taiyi-llm-v0.2.1-design.md`
- v0.2 Bridge 边界：`docs/architecture/v0.2/2026-05-31-taiyi-llm-v0.2-bridge-boundary-notes.md`
- v0.1 Bridge 边界：`docs/architecture/v0.1/2026-05-31-taiyi-llm-v0.1-bridge-boundary-notes.md`
- 依赖模板：`docs/operations/templates/host-workspace-dependencies.toml.example`
