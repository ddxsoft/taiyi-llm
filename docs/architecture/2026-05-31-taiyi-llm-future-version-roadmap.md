# Taiyi LLM Future Version Roadmap

> 日期：2026-05-31
> 状态：Draft
> 适用范围：`taiyi-llm` v0.2 及后续版本
> 基线版本：v0.1 Shared Runtime Foundation

## 1. 背景

`taiyi-llm` v0.1 已完成共享 LLM provider runtime 基线。当前 workspace 已具备核心传输契约、非流式 OpenAI-compatible 与 Anthropic adapter、Static driver、错误分类、CredentialPool、retry/fallback/suppress、runtime config 类型和 bridge fixtures。

AgentOS 与 zen-agent 项目中已经存在部分 LLM provider 功能。后续开发的核心目标不是把两个宿主的 provider 子系统整体搬入 `taiyi-llm`，而是减少重复实现：将通用 provider runtime 能力沉淀到 `taiyi-llm`，同时保留宿主自己的 port、配置存储、可观测性和 UI 语义。

## 2. 总体原则

`taiyi-llm` 应继续保持为 Taiyi 生态下的共享 LLM provider runtime，不替代宿主应用层 provider 子系统。

应共享的能力：

- HTTP adapter：OpenAI-compatible、Anthropic、Ollama 等 provider wire mapping。
- Provider error classification：auth、rate limit、context overflow、transient、overloaded、schema mismatch 等稳定失败类型。
- Credential runtime：credential ref、credential pool、轮换、redaction-safe 边界。
- Reliable runtime：retry、fallback、suppress、fallback event contract。
- Streaming contract and adapter behavior。
- Runtime config contract。
- Model catalog、capability metadata、cost metadata。

不应共享的能力：

- AgentOS `ModelRunner`。
- zen-agent `ChatModelPort`。
- AgentOS JSON decision 解析与 `_agentos.model` envelope。
- zen-agent `ProviderProfile`、trust、readiness、TUI 展示。
- 宿主 persistence，如 AgentOS `model_runs` 或 zen-agent runtime events。
- 宿主配置存储读取，如 AgentOS YAML store 或 zen-agent SQLite store。

Bridge crate 必须留在宿主仓库：

- AgentOS：`agentos-llm-bridge`
- zen-agent：`zen-agent-llm-bridge`

## 3. 版本路线总览

| 版本 | 主题 | 核心目标 | 状态 |
| --- | --- | --- | --- |
| v0.1 | Shared Runtime Foundation | 建立共享 runtime 基线 | Implemented |
| v0.2 | Host Provider Migration | 两个宿主迁移到使用 `taiyi-llm` | Planned |
| v0.2.x | Migration Hardening | 修补迁移暴露出的 contract、adapter、config 缺口 | Planned |
| v0.3 | Streaming And Provider Hardening | 产品化 streaming，增强 provider 边缘行为 | Planned |
| v0.4 | Catalog And Cost Metadata | 建立模型目录、能力标签和成本元数据 | Planned |
| v0.5+ | Production Reliability And Governance | 跨进程状态、远程凭证、网关、治理能力 | Future |

## 4. v0.1：Shared Runtime Foundation

### 4.1 状态

Implemented。

### 4.2 已交付能力

- `taiyi-llm-core`
  - `LlmDriver`
  - `LlmRequest`
  - `LlmResponse`
  - `LlmError`
  - `LlmFailureKind`
  - tool contract
  - stream event contract
- `taiyi-llm-adapters`
  - OpenAI-compatible non-streaming adapter
  - Anthropic non-streaming adapter
  - Static driver
  - provider error classification
- `taiyi-llm-reliable`
  - `CredentialPool`
  - retry
  - fallback
  - suppress
  - fallback event sink
- `taiyi-llm-config`
  - provider/profile/runtime config
  - fallback chain validation
  - bridge fixture validation
- `taiyi-llm-catalog`
  - workspace placeholder

### 4.3 明确未交付能力

- AgentOS bridge implementation。
- zen-agent bridge implementation。
- Streaming adapter productization。
- Full model catalog、cost metadata、ranking。
- OAuth、remote vault、auth gateway。
- Cross-process suppress and credential health persistence。

## 5. v0.2：Host Provider Migration

### 5.1 目标

v0.2 是宿主 provider 迁移版本。目标是让 AgentOS 与 zen-agent 的 LLM provider 主路径开始使用 `taiyi-llm`，减少 OpenAI/Anthropic adapter、错误分类、credential、fallback/retry 的重复实现。

v0.2 不以新增共享层高级能力为主，而以验证 v0.1 contract 能否承接真实宿主为主。

### 5.2 主要交付

AgentOS bridge：

- 在 AgentOS 仓库新增或改造 `agentos-llm-bridge`。
- 实现 `ModelRequest -> LlmRequest` projection。
- 实现 `LlmResponse -> ModelResult` projection。
- 将 AgentOS YAML/model profile 投影为 `LlmRuntimeConfig`。
- 将 `LlmFallbackEvent` 投影到 AgentOS 自有 `model_runs`、`model_run_attempts` 或 `model_run_events`。
- AgentOS JSON decision 解析继续留在 AgentOS。

zen-agent bridge：

- 在 zen-agent 仓库新增或改造 `zen-agent-llm-bridge`。
- 实现 `ChatCompletionRequest -> LlmRequest` projection。
- 实现 `LlmResponse -> ChatCompletionResult` projection。
- 支持 final assistant message 与 tool call 返回。
- 将 zen-agent `ProviderProfile` 投影为 `LlmRuntimeConfig`。
- zen-agent trust、readiness、profile store、TUI 展示继续留在 zen-agent。

共享迁移：

- 将宿主旧 OpenAI/Anthropic provider 主路径替换为 `taiyi-llm-adapters`。
- 将宿主旧错误分类主路径替换为 `LlmFailureKind`。
- 将宿主 fallback/retry 主路径替换为 `ReliableLlmDriver`。
- 使用 `examples/*.json` 建立 bridge contract tests。
- 旧 provider 实现可以短期保留为对照或回滚路径，验证通过后再删除。

### 5.3 不纳入 v0.2 的事项

- Streaming adapter productization。
- Catalog、cost metering、marketplace、provider ranking。
- Remote credential vault、OAuth、auth gateway。
- Cross-process suppress。
- 宿主配置存储重写。
- 将 `ModelRunner` 或 `ChatModelPort` 放进 `taiyi-llm`。

### 5.4 验收标准

- AgentOS 至少一个真实 model path 通过 `taiyi-llm.complete()` 跑通。
- zen-agent 至少普通 chat 与 tool call path 通过 `taiyi-llm.complete()` 跑通。
- 两个宿主不再直接维护重复的 OpenAI/Anthropic 主路径 adapter。
- Bridge tests 覆盖 request projection、response projection、error projection。
- `taiyi-llm` 仍不依赖 AgentOS 或 zen-agent crate。
- Secret value 不进入 error、debug、event、fixture 或 snapshot。

## 6. v0.2.x：Migration Hardening

### 6.1 目标

v0.2.x 用于修补 v0.2 宿主接入后暴露的 contract、adapter、config 和 reliability 缺口。该阶段应以真实迁移反馈为输入，不提前猜测所有 provider edge cases。

### 6.2 候选内容

OpenAI-compatible hardening：

- `response_format` 与 JSON object 模式。
- Tool call arguments 的稳定序列化与反序列化。
- Empty assistant content。
- Provider-specific request options。
- Usage、finish reason 和 raw response excerpt 映射差异。

Anthropic hardening：

- Tool use / tool result block 映射差异。
- Stop reason 映射。
- Usage 映射。
- Provider-specific beta/header options 的边界。

Error and reliability hardening：

- `LlmFailureKind` 细化。
- Auth rejected、quota exceeded、context overflow、provider overloaded、schema mismatch 等 regression tests。
- Retry-after 解析和 fallback policy 微调。
- Fallback event metadata 补充。
- Secret redaction 加强。

Config hardening：

- `LlmRuntimeConfig` projection 补字段。
- Capability validation 增强。
- Bridge fixtures 扩充。

### 6.3 验收标准

- 每个宿主迁移中发现的问题都有 regression test。
- Public API 变更有 migration note。
- 不因宿主需求把宿主 trait、DB schema、TUI state 或业务配置模型搬进 `taiyi-llm`。
- `cargo test --workspace -q` 通过。

## 7. v0.3：Streaming And Provider Hardening

### 7.1 目标

v0.3 将 v0.1 已冻结的 `LlmDriver::stream()` contract 产品化。该版本主要服务 zen-agent 的 TUI/CLI streaming 需求，同时保持 AgentOS 可继续只使用 `complete()`。

### 7.2 主要交付

- OpenAI-compatible streaming adapter。
- Anthropic streaming adapter。
- Text delta、tool call start、tool call arguments delta、tool call end、usage、message end 映射。
- Streaming error handling。
- Partial usage and finish reason handling。
- zen-agent bridge 对 `LlmStreamEvent` 的消费验证。
- Ollama adapter hardening。
- Provider-specific request options 的可控扩展。

### 7.3 不纳入 v0.3 的事项

- Provider marketplace。
- Full model ranking。
- Remote credential vault。
- Cross-process suppress。
- 宿主 TUI 实现迁入 `taiyi-llm`。

### 7.4 验收标准

- `LlmDriver::stream()` 不再只返回默认 unsupported。
- OpenAI-compatible streaming 有 adapter tests。
- Anthropic streaming 有 text delta 与 tool-use 相关 tests。
- zen-agent 可以通过 bridge 消费 `LlmStreamEvent`。
- Non-streaming `complete()` 行为不回退。
- Streaming events 不泄漏 secret value。

## 8. v0.4：Catalog And Cost Metadata

### 8.1 目标

v0.4 实现 `taiyi-llm-catalog`，在真实宿主迁移和 streaming 验证之后沉淀模型元数据、能力标签与成本估算能力。

### 8.2 主要交付

Model metadata：

- Provider id。
- Model id。
- Context window。
- Input/output modality。
- Tool support。
- Streaming support。
- JSON mode support。
- Vision/image/audio/file capability flags。

Cost metadata：

- Input token price。
- Output token price。
- Currency。
- Effective date。
- Pricing source metadata。

Runtime helpers：

- Capability validation helper。
- Cost estimation API。
- Route selection helper。
- Catalog fixture tests。

### 8.3 不纳入 v0.4 的事项

- Marketplace。
- Provider ranking based on live quality。
- 宿主 profile 存储替换。
- 自动购买、开通或管理 provider account。

### 8.4 验收标准

- 宿主可用 catalog 做 capability validation。
- 宿主可估算单次请求成本。
- Route fallback 可以参考 capability metadata。
- Catalog 不硬编码 AgentOS 或 zen-agent 的业务 profile。

## 9. v0.5+：Production Reliability And Governance

### 9.1 目标

v0.5 及后续版本处理更重的生产化可靠性和治理能力。该阶段应依赖 v0.2-v0.4 的真实运行反馈，不应提前大量设计。

### 9.2 候选方向

- Cross-process suppress。
- Credential health persistence。
- Remote credential vault。
- OAuth。
- Auth gateway。
- Provider circuit breaker。
- Richer telemetry。
- Provider marketplace。
- Provider ranking。
- Policy-based routing。
- Quota governance。
- Batch。
- File upload。
- Vision/image/audio/computer-use capability。

## 10. 近期推荐里程碑

### M1：Provider Migration Audit

目标：

- 审计 AgentOS 与 zen-agent 当前 provider 代码。
- 建立逐文件迁移矩阵。
- 判断哪些代码已被 `taiyi-llm v0.1` 覆盖，哪些应迁入 `taiyi-llm`，哪些必须留在宿主 bridge。

迁移矩阵分类：

- `Covered by taiyi-llm v0.1`：直接替换旧代码。
- `Move into taiyi-llm v0.2.x`：通用能力，但当前共享层缺失。
- `Keep in host bridge`：宿主语义，不迁。
- `Defer to v0.3+`：streaming、Ollama、catalog 等后续能力。

### M2：AgentOS Bridge Migration

目标：

- AgentOS 非流式主路径接入 `taiyi-llm`。
- 保留 AgentOS JSON decision 和 persistence 语义。
- 通过 bridge contract tests 验证 request/response/error projection。

### M3：zen-agent Bridge Migration

目标：

- zen-agent 非流式 chat 与 tool call 主路径接入 `taiyi-llm`。
- 保留 zen-agent `ProviderProfile`、trust/readiness 和 TUI 语义。
- 为 v0.3 streaming 产品化准备 bridge 边界。

## 11. 版本切分准则

- 如果能力用于替换两个宿主都重复维护的 provider runtime 代码，优先进入 `taiyi-llm`。
- 如果能力依赖宿主 port、UI、DB、workflow 或业务语义，应留在宿主 bridge。
- 如果能力尚未被真实宿主验证，先不要放入 catalog、ranking 或 marketplace。
- 如果能力会改变 `taiyi-llm-core` public contract，必须提供 migration note。
- 如果能力只服务一个宿主，但属于 provider wire protocol 或可靠性层，允许进入 `taiyi-llm`，但不得引入宿主 crate 依赖。

## 12. 一句话路线

v0.2 先让 AgentOS 与 zen-agent 用起来；v0.2.x 修迁移缺口；v0.3 产品化 streaming 和 provider edge cases；v0.4 再做 catalog/cost；v0.5+ 进入生产可靠性与治理能力。
