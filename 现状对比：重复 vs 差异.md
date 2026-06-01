**可以统一，而且非常值得做。** 两个项目都是 Rust 2021 + reqwest，底层 HTTP adapter 高度重叠；差异主要在应用层 trait 和配置模型，适合用「共享传输层 + 各自 bridge」的方式合并，而不是强行统一整个 provider 子系统。

---

## 现状对比：重复 vs 差异

| 维度             | AgentOS (`tyagent-os`)                                       | zen-agent                                                    |
| ---------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **抽象**         | `ModelRunner`                                                | `ChatModelPort`                                              |
| **请求**         | `ModelRequest`（含 run/task/process id、system_prompt、温度等） | `ChatCompletionRequest`（messages + tools）                  |
| **响应**         | `ModelResult`（文本 + JSON 解析 + usage）                    | `ChatCompletionResult`（ToolCalls / FinalAssistantMessage）  |
| **Adapter**      | static、openai_compatible                                    | stub、openai、**anthropic**                                  |
| **错误分类**     | 计划中 `LlmFailureKind`（v0.2.2）                            | 已有 `NormalizedProviderError`                               |
| **配置**         | YAML（`providers.yaml` + `model_profiles.yaml`）             | SQLite 中的 `ProviderProfile`（trust、readiness、allowed_models） |
| **Fallback**     | v0.2.2 计划 `ReliableModelRunner`                            | 文档计划 `FallbackChatModel` 装饰器                          |
| **流式**         | 本期不做                                                     | 重构重点之一                                                 |
| **Tool calling** | 类型预留，HTTP 未完整传                                      | 已完整支持                                                   |

**重复造轮子的部分（应共享）：**

- OpenAI-compat HTTP 客户端（`POST /chat/completions`、消息映射、响应解析）
- Anthropic-compat HTTP 客户端（zen-agent 已有，agentos v0.2.3 才计划）
- 失败分类（429 / auth / context overflow / transient）
- 凭证读取与轮换（CredentialPool）
- Fallback / retry 可靠性层

**不应强行合并的部分（各项目保留）：**

- zen-agent 的 `ProviderProfile` 领域模型（UUID、trust、readiness、TUI 展示）
- agentos 的 role/skill/task 路由与 `_agentos.model` envelope
- 各自的 Port trait（`ChatModelPort` / `ModelRunner`）
- 可观测性（agentos `model_run_attempts` vs zen-agent runtime events）

---

## 推荐架构：共享 crate + 双 bridge

两个 repo 是兄弟目录（`E:\taiyi-soft\tyagent-os` 与 `E:\taiyi-soft\zen-agent`），不在同一 workspace，建议新建独立仓库或目录：

```
E:\taiyi-soft\taiyi-llm\          ← 新建，两项目 path 依赖
├── taiyi-llm-core/               类型、LlmFailureKind、CredentialResolver
├── taiyi-llm-adapters/           OpenAI / Anthropic / Ollama / Static HTTP
├── taiyi-llm-config/             YAML Registry（可选 feature）
└── taiyi-llm-reliable/           Fallback / retry / suppress

tyagent-os/agentos/
└── agentos-llm-bridge/           impl ModelRunner → 调用 taiyi-llm

zen-agent/
└── zen-agent-adapters/src/llm/  薄封装 impl ChatModelPort → 调用 taiyi-llm
```

```mermaid
flowchart TB
    subgraph shared["taiyi-llm（共享）"]
        ADAPT["adapters: OpenAI / Anthropic / Ollama"]
        ERR["core: LlmFailureKind + 分类"]
        REL["reliable: fallback / retry / credential pool"]
        CFG["config: YAML registry（feature）"]
    end

    subgraph aos["AgentOS"]
        MR["ModelRunner trait"]
        YAML["config/llm/*.yaml"]
        KERNEL["kernel_loop / model_runs"]
    end

    subgraph zen["zen-agent"]
        CMP["ChatModelPort trait"]
        PROF["ProviderProfile（SQLite）"]
        TUI["TUI provider status"]
    end

    MR --> BR1["agentos-llm-bridge"]
    CMP --> BR2["zen-llm-bridge"]
    BR1 --> shared
    BR2 --> shared
    YAML --> BR1
    PROF --> BR2
    KERNEL -.-> MR
    TUI -.-> CMP
```

---

## 统一时的关键设计决策

### 1. 共享层用「传输契约」，不统一 Port trait

两个项目的 trait 语义不同，不宜强行合并：

```rust
// taiyi-llm-core：共享传输层契约（不含 orchestration 字段）
pub struct LlmCompletionRequest {
    pub messages: Vec<LlmMessage>,
    pub tools: Vec<LlmToolSpec>,
    pub system: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

pub trait LlmDriver: Send + Sync {
    async fn complete(&self, req: LlmCompletionRequest) -> Result<LlmCompletionResponse, LlmError>;
    // 可选：async fn stream(...) — zen-agent 需要，agentos 暂不需要
}
```

各项目 bridge 做映射：

- AgentOS：`ModelRequest` → `LlmCompletionRequest`，`LlmCompletionResponse` → `ModelResult`（含 JSON 解析）
- zen-agent：`ChatCompletionRequest` → `LlmCompletionRequest`，响应 → `ChatCompletionOutcome`（含 ToolCalls）

### 2. 以 zen-agent 的 adapter 为 HTTP 基线

zen-agent 的 adapter 更成熟：

- 已有 Anthropic adapter
- 已有 `NormalizedProviderError`（含 operator_note）
- 已支持 tool call 往返
- 已有 429 / prompt-too-long 等分类

agentos 的 `OpenAiCompatibleRunner` 更偏 JSON decision（`response_format: json_object`），bridge 层保留该行为即可，不必在共享层硬编码。

### 3. 以 agentos 的 YAML registry 为配置基线（可选 feature）

agentos 的 `providers.yaml` + `model_profiles.yaml` + fallback 链声明，适合 batch/worker 场景。zen-agent 可继续用 SQLite `ProviderProfile`，启动时 **投影** 为 `taiyi-llm-config` 的 runtime route，不必改存储模型。

### 4. Reliable 层只写一次

v0.2.2 的 `ReliableModelRunner` 与 zen-agent 计划的 `FallbackChatModel` 是同一问题，应在 `taiyi-llm-reliable` 实现一次，两边通过 `FallbackEventSink` trait 注入各自的可观测性。

---

## 可共享 vs 各项目保留

| 模块                   | 共享 `taiyi-llm` | AgentOS 保留    | zen-agent 保留  |
| ---------------------- | ---------------- | --------------- | --------------- |
| OpenAI HTTP adapter    | ✅                |                 |                 |
| Anthropic HTTP adapter | ✅                |                 |                 |
| Ollama adapter         | ✅                |                 |                 |
| 失败分类 / retry       | ✅                |                 |                 |
| CredentialPool         | ✅                |                 |                 |
| YAML Registry          | ✅（feature）     | role/skill 路由 |                 |
| `ModelRunner`          |                  | ✅ bridge        |                 |
| `ChatModelPort`        |                  |                 | ✅ bridge        |
| ProviderProfile 领域   |                  |                 | ✅               |
| Streaming 事件         | ✅（扩展点）      | 暂不用          | ✅ bridge 接 TUI |
| model_runs 可观测      |                  | ✅               |                 |
| runtime events         |                  |                 | ✅               |

---

## 实施路线（建议）

| 阶段   | 内容                                                         | 工期                 |
| ------ | ------------------------------------------------------------ | -------------------- |
| **P0** | 建 `E:\taiyi-soft\taiyi-llm`，从 zen-agent 抽出 OpenAI + Anthropic adapter + `NormalizedProviderError` | 2–3 天               |
| **P1** | agentos 的 `OpenAiCompatibleRunner` 改为调用共享 adapter；保留 JSON decision 在 bridge | 1–2 天               |
| **P2** | 合并失败分类，实现 `taiyi-llm-reliable`（一次 fallback/retry） | 3–4 天               |
| **P3** | agentos v0.2.2 M1–M5 直接基于共享 reliable 层；zen-agent 接 `FallbackChatModel` bridge | 与各自 refactor 并行 |
| **P4** | 加 streaming 扩展（主要服务 zen-agent）                      | 按需                 |

**最佳时机：** 两个项目都在做 provider 重构，现在合并成本最低；若各自先做完再抽，等于二次迁移。

---

## 风险与应对

| 风险                                              | 应对                                                         |
| ------------------------------------------------- | ------------------------------------------------------------ |
| 跨 repo 版本协调                                  | `taiyi-llm` 独立 semver；两项目 pin 同一 git tag             |
| trait 语义差异                                    | 共享层只用 `LlmDriver`，不统一 Port                          |
| zen-agent streaming 与 agentos 同步 JSON 需求冲突 | 共享层 `complete` + 可选 `stream`；agentos bridge 只用 `complete` |
| zen-agent ProviderProfile 很复杂                  | 共享层不管存储，只接收 runtime config struct                 |
| 两项目 reqwest 版本略有差异                       | workspace 内统一为 `0.12.x`（目前已兼容）                    |

---

## 结论

| 问题                             | 答案                                                         |
| -------------------------------- | ------------------------------------------------------------ |
| 能否统一调用独立 LLM 模块？      | **能**，且应避免各写一套 OpenAI/Anthropic HTTP               |
| 能否 100% 共用 provider 子系统？ | **不能**，配置模型和应用 trait 必须各留 bridge               |
| 谁做基线更合适？                 | **HTTP adapter + 错误分类** 以 zen-agent 为准；**YAML registry + fallback 声明** 以 agentos 为准 |
| 放哪里？                         | `E:\taiyi-soft\taiyi-llm`，两 repo 用 `path = "../taiyi-llm"` |

如果你希望推进，我可以下一步写一份 **`taiyi-llm` crate 边界 spec**：列出具体要从 zen-agent / agentos 迁哪些文件、trait 签名、以及两个 bridge 的最小接口。你更倾向 **独立 git repo** 还是 **放在 tyagent-os monorepo 顶层**？