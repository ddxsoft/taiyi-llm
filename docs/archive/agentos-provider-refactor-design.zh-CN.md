# AgentOS Provider 功能模块重构设计方案

> **文档版本**：v1.3  
> **日期**：2026-05-30  
> **目标发布**：AgentOS **v0.2.2**（M1–M5），可选 **v0.2.3**（M6–M7）  
> **参考**：oh-my-pi `@oh-my-pi/pi-ai`、OpenHuman `providers/` Rust 模块、AgentOS 已有实现  
> **变更（v1.3）**：静态评审补强——`LlmFallbackEventSink` 失败策略（去掉 fire-and-forget）；`judge_profile` 现有/目标调用链 diff；明确 v0.2.2 首个 LLM judge 接入点为 eval grader 路径  
> **变更（v1.2）**：落地 AgentOS 版本合同（v0.2.2 / v0.2.3 / v0.3+ 边界）；与 v0.2.1 Proposal Provider 区分命名  
> **变更（v1.1）**：补强 profile 失败抑制（suppress）、usage limit 文案识别、AfterTask revert policy

---

## 0. 版本合同

本文档描述 **LLM Model Provider**（`agentos-provider` + `kernel_loop` 决策路径）的运行时可靠性重构，**不是** v0.2.1 已交付的 **Proposal Provider**（`agentos-executors` / Codex 编码执行器）控制面。

| AgentOS 版本 | 副标题 | 范围 | 与本文档关系 |
|--------------|--------|------|-------------|
| **v0.2.1** | Proposal Provider Control Plane | `ProposalProviderRegistry`、executor sandbox/fallback、runtime contract | 已规划/交付；**互补，不重叠** |
| **v0.2.2** | LLM Model Provider Runtime Reliability | M1–M5：`ReliableModelRunner`、失败分类、凭证池、suppress/revert、`judge_profile` 接线、`model_runs` 扩展 | **本 refactor 主发布版本** |
| **v0.2.3**（可选） | LLM Provider Protocol Extension | M6–M7：`anthropic_compatible`、`ollama` adapter | 不阻塞 v0.2.2；多协议扩展 |
| **v0.3+** | Distributed Runtime / Mesh | NATS/Redis EventBus、multi-worker mesh、A2A、Firecracker、Operator Dashboard | **明确后置**；M8 Auth Gateway 可并入 v0.3 或独立安全版本 |

### 0.1 v0.2.2 Release Goal

> 让 `config/llm/model_profiles.yaml` 中已声明的 `fallback:` 在运行时真正生效；失败分类驱动「换凭证 / 退避重试 / 换 profile」；`judge_profile` 在 kernel 决策/eval 路径接线；每次 LLM attempt 可写入 `model_run_attempts/model_run_events` 追溯。

**v0.2.2 Release Gate（摘要）**：

- `orchestrator_strong.fallback → specialist_balanced` 在 429/502/transient 下可自动降级
- `judge_profile` 与 `model_profile` 可在不同路径使用（Creator-Verifier 分离）
- `model_runs` 保留 decision 摘要；`model_run_attempts/model_run_events` 记录 `attempt`、`failure_kind`、`from_profile`、`to_profile`
- 现有 `static` / `openai_compatible` 路径不退化；YAML 向前兼容
- multi-agent 至少一条 E2E：多 role profile + LLM fallback 场景

### 0.2 里程碑与发布映射

| 里程碑 | 目标版本 | 优先级 |
|--------|----------|--------|
| M1 失败分类 | v0.2.2 | P0 |
| M2 凭证池 | v0.2.2 | P1 |
| M3 `ReliableModelRunner` + suppress | v0.2.2 | P0 |
| M4 kernel 接线 + `llm_judge` + AfterTask revert | v0.2.2 | P0/P1 |
| M5 `model_runs` + attempt/event 可观测 | v0.2.2 | P1 |
| M6 Anthropic adapter | v0.2.3（可选） | P2 |
| M7 Ollama adapter | v0.2.3（可选） | P2 |
| M8 Auth Gateway | v0.3+ 或独立安全版本 | P2 |

### 0.3 明确不做（归入 v0.3+ 或更后）

- 分布式 provider marketplace / live discovery
- multi-worker LLM 路由 mesh、A2A mailbox
- OpenHuman 式 local/remote 智能路由（除非 v0.3 单独立项）
- oh-my-pi 式 40+ provider / OAuth 生态
- 流式输出（本期仅预留 `ModelRunner` 扩展点，见 ADR-002）

### 0.4 相关版本文档

- v0.2.1 Proposal Provider：`docs/architecture/v0.2.1/2026-05-12-agentos-v0.2.1-design.md`
- LLM 配置基线：`docs/agentos-provider.md`
- v0.3+ 分布式能力：见 `docs/architecture/v0.2/` 与 `v0.2.1/` 中 *Explicitly Deferred* 章节

---

## 1. 现状评估与差距分析

### 1.1 三方设计对照

| 维度 | oh-my-pi (omp) | OpenHuman | AgentOS 现状 |
|------|---------------|-----------|-------------|
| **语言/形态** | TypeScript monorepo | Rust 单体 | Rust workspace |
| **Provider 抽象** | `StreamFunction<TApi>` 函数式契约 | `Provider` trait + 装饰器链 | `ModelRunner` trait（极简） |
| **路由机制** | `stream()` 按 `model.api` switch | Factory 字符串 + 装饰器链 | `build_model_runner` 按 `ProviderKind` |
| **Provider 种类** | 40+ 协议实现 | 1个兼容适配器 + 1个后端包装 | static + openai_compatible |
| **运行时 Fallback** | ✅ 会话级 `#tryRetryModelFallback` | ✅ `ReliableProvider` 三重循环 | ❌ 仅校验，未消费 |
| **失败 profile 抑制** | ✅ `#isRetryFallbackSelectorSuppressed` | ❌ | ❌ v1.1 设计 `ProfileSuppressRegistry` |
| **Fallback revert** | ✅ `cooldown-expiry` 会话恢复 | ❌ | ❌ v1.1 设计 `AfterTask` |
| **失败分类** | `isRetryableUpstreamError` + `isUsageLimitError` | `non_retryable / rate_limited / context_window` | ❌ 直接 `?` 传播 |
| **重试** | 指数退避 + 凭证轮换 | `provider_retries` + backoff | ❌ `max_retries` 未接入 |
| **凭证管理** | `AuthStorage` SQLite + OAuth + round-robin | `auth-profiles.json` + round-robin | `api_key_env` 单 key |
| **Judge/Executor profile** | N/A（统一 modelRoles） | workload 字段 | 已解析但 kernel 未接线 |
| **Tool Calling** | `Context.tools` + 流式参数 | Native + PromptGuided 双轨 | 类型预留，HTTP 未传 |
| **流式输出** | `AssistantMessageEventStream` | `ProviderDelta` + `StreamChunk` | ❌ 未实现 |
| **多协议** | Anthropic/OpenAI/Bedrock/Vertex/Ollama/… | OpenAI-compat 统一 | OpenAI-compat 统一 |
| **可观测** | `retry_fallback_applied/succeeded` 事件 | Sentry + 事件总线 | `model_runs` 表（基础） |

### 1.2 核心差距

```
AgentOS YAML 配置层 ──已完整──▶  profiles / fallback 声明
                                        │
                              ★ 运行时未消费 ★
                                        │
                              kernel_loop 单次 resolve_profile
                                        │
                              OpenAiCompatibleRunner.run()
                              （无重试，无 fallback，无失败分类）
```

**最高优先级问题**：`fallback_profiles` 已解析进 `ResolvedModelRoute`，但 `kernel_loop` 调用 `build_model_runner` 后直接 `run()`，失败即报错，fallback 形同虚设。

---

## 2. 重构目标

1. **P0**：实现运行时 Fallback 闭环——YAML 里的 `fallback:` 真正起作用
2. **P0**：失败分类驱动「换凭证 / 退避重试 / 换 profile」三种策略
3. **P1**：`judge_profile` / `executor_profile` 在 kernel 中接线
4. **P1**：`model_runs` 摘要 + `model_run_attempts/model_run_events` 增强——每次 attempt 均记录，可追溯 fallback 路径
5. **P1**：多 key 凭证池——支持 `api_key_env` 数组，429 时自动轮换
6. **P1**：失败 profile 抑制（`suppress_failed_profile_secs`）——避免 fallback 链反复踩同一失败 profile
7. **P1**：usage limit 文案识别——对齐 omp `isUsageLimitError`，不依赖 HTTP 429 状态码
8. **P1**：`AfterTask` revert policy——task 结束后恢复 primary profile（worker 侧 omp `cooldown-expiry` 等价物）
9. **P2**：增加 Anthropic 原生适配器（`anthropic_compatible` ProviderKind）
10. **P2**：Auth Gateway 边界——worker 只持 gateway token
11. **P3**：流式输出扩展点预留（不在本期实现）

---

## 3. 总体架构

### 3.1 分层架构图

```
┌────────────────────────────────────────────────────────────┐
│                      kernel_loop                           │
│  decide_single_task()                                      │
│   ├─ TaskModelSelection::from_task_input()                 │
│   ├─ registry.resolve_profile(profile_id)                  │
│   └─ ReliableModelRunner::new(primary + chain).run(req) ◀─┐│
└────────────────────────────────────────────────────────────┘│
                                                              │
┌────────────────────────────────────────────────────────────┐│
│              ReliableModelRunner（新增）                    ││
│  ┌─────────────────────────────────────────────────────┐   ││
│  │  chain = [primary_route, fallback_route_1, ...]     │   ││
│  │  for route in chain:                                │   ││
│  │    loop attempt in 0..max_retries:                  │   ││
│  │      match classify(run_once(route, req)):          │   ││
│  │        Ok  → return Ok                              │   ││
│  │        RateLimited → rotate_credential / backoff    │   ││
│  │        Transient   → backoff + retry                │   ││
│  │        ContextOverflow → skip to next profile       │   ││
│  │        NonRetryable    → skip to next profile       │   ││
│  │        AuthRejected    → rotate_credential          │   ││
│  │  skip suppressed profile（suppress registry）      │   ││
│  │  profile 耗尽 → note_suppress + 下一候选           │   ││
│  └─────────────────────────────────────────────────────┘   ││
│  每次 attempt 写 model_run_attempts/events（profile/reason）││
│  task 结束 → maybe_revert_primary（AfterTask policy）       ││
└────────────────────────────────────────────────────────────┘│
                                                              │
┌───────────────────────────────────┐  ┌────────────────────┐│
│  build_model_runner(route) ───────┼──▶ ProviderRunner    ││
│  match route.provider_kind:       │  │ (现有扩展)        ││
│    Static        → StaticRunner   │  │                   ││
│    OpenAiCompat  → OAIRunner      │  └────────────────────┘│
│    AnthropicComp → AnthropicRunner│         ↑              │
│    Ollama        → OllamaRunner   │─────────┘              │
└───────────────────────────────────┘                        │
                                                             │
┌────────────────────────────────────────────────────────────┘
│  ProviderRegistry
│    resolve_profile() → ResolvedModelRoute + fallback chain
│    credential_pool: CredentialPool（新增）
└────────────────────────────────────────────────────────────
```

### 3.2 与现有代码的关系

| 组件 | 变更类型 | 说明 |
|------|----------|------|
| `agentos-cognition/model.rs` | **扩展** | 新增 `LlmFailureKind` 与 `LlmCallError`；失败走 typed error，不把 HTTP/body 信息压进 anyhow 字符串 |
| `agentos-provider/config.rs` | **扩展** | 新增 `AnthropicCompatible`、`Ollama` ProviderKind；`api_key_env` 支持数组 |
| `agentos-provider/selection.rs` | **扩展** | `ResolvedModelRoute` 增加 `api_key_env_names: Vec<String>`；凭证值由 `CredentialPool` 注入 runner |
| `agentos-provider/registry.rs` | **扩展** | 新增递归 fallback 链展开能力（去重 + cycle detection） |
| `agentos-provider/runners/` | **新增** | `reliable.rs`、`anthropic_compatible.rs`、`ollama.rs` |
| `agentos-provider/credential.rs` | **新增** | `CredentialPool` 实现 |
| `agentos-provider/suppress.rs` | **新增** | `ProfileSuppressRegistry`——失败 profile 冷却抑制 |
| `agentos-kernel/kernel_loop.rs` | **修改** | 用 `ReliableModelRunner` 替换直接 `build_model_runner` + `run()`；task 结束 `await revert_after_task` |
| `agentos-kernel/llm_judge.rs` | **新增** | `run_llm_judge`：`judge_profile` + `ReliableModelRunner` → `GradeSummary` |
| `agentos-kernel/worker/terminal.rs` | **修改** | `decide_eval_gate_for_success` 在 `enable_llm_judge` 时调用 `run_llm_judge` |
| `agentos-storage/model_runs_repo.rs` | **扩展** | 保留 `model_runs` 一次 decision 一条记录；新增 `model_run_attempts` / `model_run_events` + `ModelRunFallbackEventSink` |

---

## 4. 详细设计

### 4.1 失败分类（P0）

参考 oh-my-pi `isRetryableUpstreamError` 与 OpenHuman `ReliableProvider` 的分类逻辑，
在 `agentos-cognition` 中统一定义：

```rust
// crates/agentos-cognition/src/model.rs（新增）

/// LLM 调用失败的归一化分类
/// 驱动 ReliableModelRunner 的三种策略：换凭证 / 退避重试 / 换 profile
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmFailureKind {
    /// API Key 缺失或格式错误（无法重试）
    AuthMissing,
    /// 401 —— Key 被拒绝，可尝试轮换
    AuthRejected,
    /// 429 / 402 配额耗尽，可退避或轮换 key
    RateLimited { retry_after_ms: Option<u64> },
    /// 上下文窗口溢出，换更大 profile
    ContextOverflow,
    /// 502 / 503 / 网络超时，可退避重试
    Transient,
    /// 400 / 参数校验失败等，不可重试
    NonRetryable,
}

impl LlmFailureKind {
    pub fn is_credential_rotatable(&self) -> bool {
        matches!(self, Self::AuthRejected | Self::RateLimited { .. })
    }

    pub fn is_retryable_within_profile(&self) -> bool {
        matches!(self, Self::Transient | Self::RateLimited { .. })
    }

    pub fn should_skip_to_next_profile(&self) -> bool {
        matches!(
            self,
            Self::AuthMissing | Self::ContextOverflow | Self::NonRetryable
        )
    }

    pub fn with_retry_after(self, retry_after_ms: Option<u64>) -> Self {
        match self {
            Self::RateLimited { .. } => Self::RateLimited { retry_after_ms },
            other => other,
        }
    }
}

/// 从 HTTP 状态码 + 响应体推断 LlmFailureKind
///
/// 注意：usage/quota 类错误常返回 400/403 而非 429，必须先检查 body 文案
/// （对齐 oh-my-pi `isUsageLimitError` + `isRetryableUpstreamError`）
pub fn classify_llm_failure(status: Option<u16>, body: &str) -> LlmFailureKind {
    // 1. 文案优先：usage limit 即使 status 非 429 也应视为 RateLimited + 可轮换凭证
    if is_usage_limit_error(body) {
        return LlmFailureKind::RateLimited {
            retry_after_ms: parse_retry_after_ms(body),
        };
    }

    match status {
        Some(401) => LlmFailureKind::AuthRejected,
        Some(429) => LlmFailureKind::RateLimited {
            retry_after_ms: parse_retry_after_ms(body),
        },
        Some(402) => LlmFailureKind::RateLimited { retry_after_ms: None },
        Some(400) if is_context_overflow_error(body) => LlmFailureKind::ContextOverflow,
        Some(400) => LlmFailureKind::NonRetryable,
        Some(s) if (500..600).contains(&s) => LlmFailureKind::Transient,
        None => LlmFailureKind::Transient, // 网络超时
        _ => LlmFailureKind::NonRetryable,
    }
}

/// 对齐 oh-my-pi `packages/ai/src/rate-limit-utils.ts` 的 `isUsageLimitError`
///
/// 覆盖场景：
/// - OpenAI Codex: "You have hit your ChatGPT usage limit"
/// - Anthropic: "usage_limit_reached"
/// - Google/Gemini: "resource_exhausted" / "RESOURCE_EXHAUSTED"
/// - 通用: quota exceeded / limit_reached / usage_not_included
fn is_usage_limit_error(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "usage limit",
        "usage_limit_reached",
        "usage_not_included",
        "limit_reached",
        "quota exceeded",
        "quota_exceeded",
        "resource exhausted",
        "resource_exhausted",
        "hit your chatgpt usage",
        "billing hard limit",
        "insufficient_quota",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
        || regex_lite::Regex::new(r"usage.?limit|quota.?exceeded|resource.?exhausted")
            .map(|re| re.is_match(&lower))
            .unwrap_or(false)
}

fn parse_retry_after_ms(body: &str) -> Option<u64> {
    // 从 JSON body 或 Retry-After 头解析（runner 层传入时已合并）
    body.split("retry_after")
        .nth(1)
        .and_then(|s| s.chars().filter(|c| c.is_ascii_digit()).collect::<String>().parse().ok())
        .map(|secs| secs * 1000)
}

fn is_context_overflow_error(body: &str) -> bool {
    // 常见模型的上下文超出错误关键词
    body.contains("context_length_exceeded")
        || body.contains("maximum context length")
        || body.contains("context window")
        || body.contains("too many tokens")
}
```

**关键落地约束**：分类输入必须来自 runner 的结构化错误，而不是从 `anyhow` / `reqwest` 错误字符串反向解析。现有
`OpenAiCompatibleRunner` 的 `.error_for_status()?` 会丢失响应 body 与 `Retry-After` header；M1 必须先把 provider runner
改为显式读取 `status + headers + body`，再返回 `LlmCallError`。

```rust
#[derive(Debug, Clone, thiserror::Error)]
#[error("llm call failed: status={status:?}, kind={kind:?}, body={body}")]
pub struct LlmCallError {
    pub status: Option<u16>,
    pub body: String,
    pub retry_after_ms: Option<u64>,
    pub kind: LlmFailureKind,
    pub provider_id: String,
    pub profile_id: String,
}

impl LlmCallError {
    pub fn from_http(
        provider_id: String,
        profile_id: String,
        status: u16,
        retry_after_ms: Option<u64>,
        body: String,
    ) -> Self {
        let kind = classify_llm_failure(Some(status), &body)
            .with_retry_after(retry_after_ms);
        Self {
            status: Some(status),
            body,
            retry_after_ms,
            kind,
            provider_id,
            profile_id,
        }
    }
}
```

provider runner 侧必须采用如下模式，确保失败分类可测试、可观测：

```rust
let response = self.client.post(url).send().await?;
let status = response.status();
let retry_after_ms = parse_retry_after_header(response.headers());
let body = response.text().await.unwrap_or_default();
if !status.is_success() {
    return Err(LlmCallError::from_http(
        route.provider_id.clone(),
        route.profile_id.clone(),
        status.as_u16(),
        retry_after_ms,
        body,
    ).into());
}
let response_json: Value = serde_json::from_str(&body)?;
```

**单元测试覆盖**（M1 必做）：

| 输入 | 期望 `LlmFailureKind` |
|------|----------------------|
| status=429, body="" | `RateLimited` |
| status=400, body=`usage_limit_reached` | `RateLimited`（非 NonRetryable） |
| status=403, body=`resource_exhausted` | `RateLimited` |
| status=401, body="" | `AuthRejected` |
| status=400, body=`context_length_exceeded` | `ContextOverflow` |
| status=503, body="" | `Transient` |

`ModelResult` 保持成功结果语义，不新增 `failure_kind`。原因是当前绝大多数 provider 调用失败走 `Result::Err`，把失败分类塞进
`ModelResult` 会产生“双通道失败”并增加 kernel 解析分支。失败分类统一通过 `LlmCallError.kind` 进入 `ReliableModelRunner`。

```rust
pub struct ModelResult {
    pub ok: bool,
    pub output: ModelOutput,
    pub usage: ModelUsage,
    pub finish_reason: Option<String>,
    pub error: Option<String>,
}
```

---

### 4.2 凭证池（P1 → 实现 P0 完整 fallback 的前提）

参考 oh-my-pi `AuthStorage` round-robin 思路，以最小化方式在 Rust 实现：

```rust
// crates/agentos-provider/src/credential.rs（新增）

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// 从多个环境变量读取 API Key，round-robin 轮换
/// 对应 YAML：api_key_env: [SILICONFLOW_API_KEY, SILICONFLOW_API_KEY_BACKUP]
pub struct CredentialPool {
    keys: Vec<String>,          // 启动时展开的 key 值
    cursor: Arc<AtomicUsize>,   // 当前使用位置
}

impl CredentialPool {
    /// 从环境变量名列表加载 key 值（忽略未设置的变量）
    pub fn from_env_names(env_names: &[String]) -> Result<Self, String> {
        let keys: Vec<String> = env_names
            .iter()
            .filter_map(|name| std::env::var(name).ok())
            .collect();
        if keys.is_empty() {
            return Err(format!(
                "no API keys found in env vars: {}",
                env_names.join(", ")
            ));
        }
        Ok(Self {
            keys,
            cursor: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// 无鉴权 provider（static / ollama allow_unauthenticated）使用
    pub fn unauthenticated() -> Self {
        Self {
            keys: Vec::new(),
            cursor: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// 获取当前 key（粘性，同一次请求生命周期内不变）
    pub fn current_key(&self) -> Option<&str> {
        if self.keys.is_empty() {
            return None;
        }
        let idx = self.cursor.load(Ordering::Relaxed) % self.keys.len();
        Some(&self.keys[idx])
    }

    /// 轮换到下一个 key（401 / 429 时调用）
    /// 返回新 key；若只有一个 key 则返回 None（表示无法轮换）
    pub fn rotate(&self) -> Option<&str> {
        if self.keys.len() <= 1 {
            return None;
        }
        let next = self.cursor.fetch_add(1, Ordering::Relaxed) + 1;
        Some(&self.keys[next % self.keys.len()])
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }
}
```

**YAML 配置扩展**（向前兼容，`api_key_env` 支持字符串或数组）：

```yaml
# config/llm/providers.yaml
providers:
  siliconflow_default:
    kind: openai_compatible
    base_url: https://api.siliconflow.cn/v1
    # 支持单 key（现有格式）
    api_key_env: SILICONFLOW_API_KEY
    timeout_ms: 30000
    max_retries: 2

  siliconflow_pool:
    kind: openai_compatible
    base_url: https://api.siliconflow.cn/v1
    # 新增：数组格式，启用凭证池
    api_key_env:
      - SILICONFLOW_API_KEY
      - SILICONFLOW_API_KEY_BACKUP
      - SILICONFLOW_API_KEY_RESERVE
    timeout_ms: 30000
    max_retries: 3
```

`config.rs` 中 `api_key_env` 类型改为：

```rust
/// 单个环境变量名或多个（凭证池）
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum ApiKeyEnvSpec {
    Single(String),
    Multiple(Vec<String>),
}

impl ApiKeyEnvSpec {
    pub fn to_env_names(&self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s.clone()],
            Self::Multiple(v) => v.clone(),
        }
    }
}
```

`ResolvedModelRoute` 不保存 API key 明文，只保存环境变量名；runner 构造时再由 `CredentialPool` 解析和注入凭证值：

```rust
pub struct ResolvedModelRoute {
    pub profile_id: String,
    pub provider_id: String,
    pub provider_kind: ProviderKind,
    pub model: String,
    pub base_url: Option<String>,
    pub api_key_env_names: Vec<String>,
    pub timeout_ms: Option<u64>,
    pub max_retries: Option<u32>,
    pub temperature_milli: u32,
    pub max_output_tokens: u32,
    pub fallback_profiles: Vec<String>,
}
```

provider runner 不再直接读取 `std::env::var(route.api_key_env)`；它接收 `ProviderCredential`，这样
`ReliableModelRunner` 可以在 401/429 后轮换 key 并重建单次 runner。

```rust
#[derive(Debug, Clone)]
pub enum ProviderCredential {
    Bearer(String),
    ApiKey(String),
    None,
}

pub fn build_single_runner(
    route: &ResolvedModelRoute,
    credential: ProviderCredential,
) -> Result<Box<dyn ModelRunner>, String> {
    // match ProviderKind and inject credential into concrete runner
}
```

---

### 4.2.1 失败 Profile 抑制（P1，对齐 omp `#isRetryFallbackSelectorSuppressed`）

omp 在 rate limit / usage limit 后对当前 selector 写入 cooldown（`#noteRetryFallbackCooldown` → `modelRegistry.suppressSelector`），
fallback 链遍历时跳过仍在冷却期的候选，避免「A 失败 → B 失败 → 又试 A」的 ping-pong。

AgentOS 以 **profile_id** 为粒度（无 omp 的 `provider/id:thinkingLevel` selector 语法），
在 worker 进程内维护 `ProfileSuppressRegistry`：

```rust
// crates/agentos-provider/src/suppress.rs（新增）

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// profile_id → 抑制截止时间（进程内共享，跨 task 生效）
#[derive(Debug, Clone, Default)]
pub struct ProfileSuppressRegistry {
    inner: Arc<Mutex<HashMap<String, Instant>>>,
}

impl ProfileSuppressRegistry {
    pub fn is_suppressed(&self, profile_id: &str) -> bool {
        let mut guard = self.inner.lock().unwrap();
        if let Some(until) = guard.get(profile_id) {
            if Instant::now() < *until {
                return true;
            }
            guard.remove(profile_id);
        }
        false
    }

    /// profile 耗尽（重试 + 凭证轮换均失败）后调用
    pub fn suppress(&self, profile_id: &str, duration: Duration) {
        let until = Instant::now() + duration;
        self.inner.lock().unwrap().insert(profile_id.to_string(), until);
    }

    /// 按失败类型计算冷却时长（对齐 omp `parseRateLimitReason` + `calculateRateLimitBackoffMs`）
    pub fn suppress_for_failure(
        &self,
        profile_id: &str,
        kind: &LlmFailureKind,
        retry_after_ms: Option<u64>,
        default_secs: u64,
    ) {
        let duration = if let Some(ms) = retry_after_ms {
            Duration::from_millis(ms)
        } else {
            match kind {
                LlmFailureKind::RateLimited { .. } => Duration::from_secs(default_secs),
                LlmFailureKind::AuthRejected => Duration::from_secs(300), // 5 min
                LlmFailureKind::Transient => Duration::from_secs(20),
                _ => Duration::from_secs(default_secs),
            }
        };
        self.suppress(profile_id, duration);
    }

    pub fn clear(&self, profile_id: &str) {
        self.inner.lock().unwrap().remove(profile_id);
    }
}
```

`clear()` 仅用于显式运维或测试，不由 `AfterTask` revert 调用。revert 清理的是“本 task 当前 active profile”状态；
suppress 清理的是“某 profile 在冷却期内不应再被尝试”的失败状态。二者必须分离，否则 primary 因 429/usage limit 被抑制后会在
task 结束时立刻被解除，下一 task 继续踩同一失败 profile。

**YAML 配置**（新增 `config/llm/fallback_policy.yaml`，可选，有默认值）：

```yaml
llm_fallback:
  # 默认 3600s，对齐 omp suppress cooldown 量级
  suppress_failed_profile_secs: 3600
  revert_policy: after_task   # never | after_task（本期实现 after_task）
```

`LlmFallbackPolicy` 增加字段：

```rust
pub struct LlmFallbackPolicy {
    // ... 现有字段 ...
    /// profile 失败后抑制时长（秒，默认 3600）
    pub suppress_failed_profile_secs: u64,
    pub revert_policy: FallbackRevertPolicy,
    /// 进程级抑制表（由 ProviderRegistry 或 kernel 注入共享实例）
    pub suppress_registry: Arc<ProfileSuppressRegistry>,
}
```

**ReliableModelRunner 链构建时过滤**：

fallback 链必须递归展开，覆盖 `A.fallback = [B]`、`B.fallback = [C]` 的多级配置；同时做去重和 cycle detection，避免
`A -> B -> A` 无限递归。链中遇到 suppressed profile 时跳过该 profile，但仍可继续展开它的 fallback，以支持“primary 暂时失败但
primary 的后备仍可用”的场景。

```rust
use std::collections::HashSet;

fn build_effective_chain(
    registry: &ProviderRegistry,
    primary: ResolvedModelRoute,
    suppress: &ProfileSuppressRegistry,
) -> Result<Vec<ResolvedModelRoute>, String> {
    let mut chain = Vec::new();
    let mut seen = HashSet::new();
    append_route_and_fallbacks(registry, primary, suppress, &mut seen, &mut chain)?;
    Ok(chain)
}

fn append_route_and_fallbacks(
    registry: &ProviderRegistry,
    route: ResolvedModelRoute,
    suppress: &ProfileSuppressRegistry,
    seen: &mut HashSet<String>,
    chain: &mut Vec<ResolvedModelRoute>,
) -> Result<(), String> {
    if !seen.insert(route.profile_id.clone()) {
        return Ok(());
    }

    let fallback_ids = route.fallback_profiles.clone();
    if suppress.is_suppressed(&route.profile_id) {
        tracing::info!("reliable_runner: skip suppressed profile `{}`", route.profile_id);
    } else {
        chain.push(route);
    }

    for fallback_id in fallback_ids {
        let fallback_route = registry.resolve_profile(&fallback_id)?;
        append_route_and_fallbacks(registry, fallback_route, suppress, seen, chain)?;
    }
    Ok(())
}
```

**profile 耗尽时写入抑制**（在 `continue 'profile` 前）：

```rust
self.policy.suppress_registry.suppress_for_failure(
    &route.profile_id,
    &kind,
    retry_after_ms,
    self.policy.suppress_failed_profile_secs,
);
self.emit_event(LlmFallbackEvent::ProfileSuppressed {
    profile_id: route.profile_id.clone(),
    until_secs: self.policy.suppress_failed_profile_secs,
    reason: kind,
}).await;
```

---

### 4.3 ReliableModelRunner（P0 核心）

参考 OpenHuman `ReliableProvider` 三重循环 + oh-my-pi `#tryRetryModelFallback` 的会话级 fallback 闭环：

```rust
// crates/agentos-provider/src/runners/reliable.rs（新增）

use crate::credential::CredentialPool;
use crate::registry::ProviderRegistry;
use crate::selection::ResolvedModelRoute;
use crate::runners::ProviderCredential;
use agentos_cognition::{
    LlmCallError, LlmFailureKind, ModelRequest, ModelResult, ModelRunner,
};
use anyhow::Result;
use async_trait::async_trait;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::sleep;

/// Fallback 策略配置
#[derive(Debug, Clone)]
pub struct LlmFallbackPolicy {
    /// 每个 profile 内的最大重试次数（默认 2）
    pub max_retries_per_profile: u32,
    /// 初始退避时间（毫秒，默认 500）
    pub base_delay_ms: u64,
    /// 最大退避时间（毫秒，默认 8000）
    /// 超过此时间 → 立即切换下一个 profile，不再等待
    pub max_delay_ms: u64,
    /// profile 失败后抑制时长（秒，默认 3600）
    pub suppress_failed_profile_secs: u64,
    /// fallback 后是否在 task 结束时恢复 primary profile
    pub revert_policy: FallbackRevertPolicy,
    /// 进程级 profile 抑制表
    pub suppress_registry: Arc<ProfileSuppressRegistry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackRevertPolicy {
    /// 不自动恢复
    Never,
    /// 本次 task 结束后恢复 primary（**本期默认并实现**）
    AfterTask,
}

impl Default for LlmFallbackPolicy {
    fn default() -> Self {
        Self {
            max_retries_per_profile: 2,
            base_delay_ms: 500,
            max_delay_ms: 8_000,
            suppress_failed_profile_secs: 3600,
            revert_policy: FallbackRevertPolicy::AfterTask,
            suppress_registry: Arc::new(ProfileSuppressRegistry::default()),
        }
    }
}

/// Fallback 事件，供 kernel 写入 model_runs / diagnostics
#[derive(Debug, Clone)]
pub enum LlmFallbackEvent {
    AttemptStarted {
        profile_id: String,
        attempt: u32,
    },
    AttemptFailed {
        profile_id: String,
        attempt: u32,
        failure_kind: LlmFailureKind,
        error_message: String,
    },
    ProfileFallback {
        from_profile: String,
        to_profile: String,
        reason: LlmFailureKind,
    },
    CredentialRotated {
        provider_id: String,
        new_key_index: usize,
    },
    Succeeded {
        profile_id: String,
        total_attempts: u32,
    },
    AllFailed {
        profiles_tried: Vec<String>,
        last_error: String,
    },
    ProfileSuppressed {
        profile_id: String,
        until_secs: u64,
        reason: LlmFailureKind,
    },
    ProfileReverted {
        from_profile: String,
        to_profile: String,
        task_id: Uuid,
    },
}

#[async_trait]
pub trait LlmFallbackEventSink: Send + Sync {
    /// 写入 fallback/attempt 事件。实现方应把 DB/IO 错误显式返回，便于测试与指标。
    async fn emit(&self, event: LlmFallbackEvent) -> Result<()>;
}

/// task 级 fallback 状态（仅 `AfterTask` policy 使用）
#[derive(Debug, Clone)]
pub struct ActiveProfileFallback {
    pub primary_profile_id: String,
    pub active_profile_id: String,
    pub task_id: Uuid,
}

/// 可靠 ModelRunner：封装重试 + 凭证轮换 + profile fallback + suppress + revert
///
/// 参考：
/// - OpenHuman `ReliableProvider`（三重循环）
/// - oh-my-pi `#tryRetryModelFallback`（会话级 fallback 链）
pub struct ReliableModelRunner {
    /// 有序 fallback 链：primary 在前，alternates 在后（已过滤 suppressed）
    chain: Vec<(ResolvedModelRoute, CredentialPool)>,
    primary_profile_id: String,
    policy: LlmFallbackPolicy,
    /// task 内若发生 profile fallback，记录以便 task 结束时 revert
    active_fallback: Arc<Mutex<Option<ActiveProfileFallback>>>,
    /// 事件 sink（可选）：供 kernel 写 model_run_events/model_run_attempts
    event_sink: Option<Arc<dyn LlmFallbackEventSink>>,
}

impl ReliableModelRunner {
    pub fn new(
        registry: &ProviderRegistry,
        primary_route: ResolvedModelRoute,
        policy: LlmFallbackPolicy,
        event_sink: Option<Arc<dyn LlmFallbackEventSink>>,
    ) -> Result<Self, String> {
        let primary_profile_id = primary_route.profile_id.clone();
        let suppress = &policy.suppress_registry;
        let chain = build_effective_chain(registry, primary_route, suppress)?;

        let chain_with_creds = chain
            .into_iter()
            .map(|route| {
                let pool = if route.api_key_env_names.is_empty() {
                    CredentialPool::unauthenticated()
                } else {
                    CredentialPool::from_env_names(&route.api_key_env_names)?
                };
                Ok((route, pool))
            })
            .collect::<std::result::Result<Vec<_>, String>>()?;

        Ok(Self {
            chain: chain_with_creds,
            primary_profile_id,
            policy,
            active_fallback: Arc::new(Mutex::new(None)),
            event_sink,
        })
    }

    /// task 决策完成后由 kernel await；`AfterTask` 时恢复 primary 并 emit revert 事件
    pub async fn revert_after_task(&self, task_id: Uuid) {
        if self.policy.revert_policy != FallbackRevertPolicy::AfterTask {
            return;
        }
        let revert_event = {
            let mut guard = self.active_fallback.lock().unwrap();
            let Some(state) = guard.take() else {
                return;
            };
            if state.task_id != task_id {
                *guard = Some(state);
                return;
            }
            LlmFallbackEvent::ProfileReverted {
                from_profile: state.active_profile_id.clone(),
                to_profile: state.primary_profile_id.clone(),
                task_id,
            }
        };
        self.emit_event(revert_event).await;
        // 注意：这里不清除 suppress。revert 只清理 active fallback 状态，
        // suppress 仍按冷却时间自然过期，避免下一 task 立即重试失败 primary。
    }

    fn record_profile_fallback(&self, from: &str, to: &str, task_id: Uuid) {
        if from == self.primary_profile_id {
            let mut guard = self.active_fallback.lock().unwrap();
            *guard = Some(ActiveProfileFallback {
                primary_profile_id: self.primary_profile_id.clone(),
                active_profile_id: to.to_string(),
                task_id,
            });
        }
        // emit ProfileFallback 在 run() 循环内
    }

    async fn note_profile_exhausted(
        &self,
        profile_id: &str,
        kind: &LlmFailureKind,
        retry_after_ms: Option<u64>,
    ) {
        self.policy.suppress_registry.suppress_for_failure(
            profile_id,
            kind,
            retry_after_ms,
            self.policy.suppress_failed_profile_secs,
        );
        self.emit_event(LlmFallbackEvent::ProfileSuppressed {
            profile_id: profile_id.to_string(),
            until_secs: self.policy.suppress_failed_profile_secs,
            reason: kind.clone(),
        })
        .await;
    }

    /// 统一事件写入入口：await sink，失败不影响 LLM 主路径（best-effort 可观测）
    async fn emit_event(&self, event: LlmFallbackEvent) {
        let Some(sink) = &self.event_sink else {
            return;
        };
        if let Err(err) = sink.emit(event).await {
            tracing::warn!(error = %err, "llm fallback event sink write failed");
            // 指标：llm_fallback_event_sink_failures_total{event_type=...}
        }
    }

    fn compute_backoff(&self, attempt: u32) -> u64 {
        let delay = self.policy.base_delay_ms * (1u64 << attempt.min(6));
        delay.min(self.policy.max_delay_ms)
    }
}

#[async_trait]
impl ModelRunner for ReliableModelRunner {
    async fn run(&self, req: ModelRequest) -> Result<ModelResult> {
        let mut profiles_tried: Vec<String> = Vec::new();
        let mut total_attempts: u32 = 0;
        let mut last_error = String::new();

        'profile: for (route, cred_pool) in &self.chain {
            // 链构建时已过滤，此处二次防御（并发 task 可能刚写入 suppress）
            if self.policy.suppress_registry.is_suppressed(&route.profile_id) {
                tracing::debug!("skip suppressed profile `{}`", route.profile_id);
                continue 'profile;
            }
            profiles_tried.push(route.profile_id.clone());

            let mut attempt: u32 = 0;
            loop {
                total_attempts += 1;
                self.emit_event(LlmFallbackEvent::AttemptStarted {
                    profile_id: route.profile_id.clone(),
                    attempt,
                }).await;

                // 用当前凭证构造实际 runner（支持 key 轮换后重建）
                let credential = cred_pool
                    .current_key()
                    .map(|key| ProviderCredential::Bearer(key.to_string()))
                    .unwrap_or(ProviderCredential::None);
                let runner = match super::build_single_runner(route, credential) {
                    Ok(runner) => runner,
                    Err(e) => {
                        last_error = e.clone();
                        self.emit_event(LlmFallbackEvent::AttemptFailed {
                            profile_id: route.profile_id.clone(),
                            attempt,
                            failure_kind: LlmFailureKind::AuthMissing,
                            error_message: e,
                        }).await;
                        continue 'profile;
                    }
                };

                match runner.run(req.clone()).await {
                    Ok(result) => {
                        self.emit_event(LlmFallbackEvent::Succeeded {
                            profile_id: route.profile_id.clone(),
                            total_attempts,
                        }).await;
                        return Ok(result);
                    }
                    Err(err) => {
                        let err_str = err.to_string();
                        let call_error = err.downcast_ref::<LlmCallError>();
                        let kind = call_error
                            .map(|e| e.kind.clone())
                            .unwrap_or(LlmFailureKind::Transient);
                        let retry_after_ms = call_error.and_then(|e| e.retry_after_ms);
                        last_error = err_str.clone();

                        self.emit_event(LlmFallbackEvent::AttemptFailed {
                            profile_id: route.profile_id.clone(),
                            attempt,
                            failure_kind: kind.clone(),
                            error_message: err_str,
                        }).await;

                        // 1. 可轮换凭证 → 先尝试换 key（不换 profile）
                        if kind.is_credential_rotatable() {
                            if let Some(_new_key) = cred_pool.rotate() {
                                self.emit_event(LlmFallbackEvent::CredentialRotated {
                                    provider_id: route.provider_id.clone(),
                                    new_key_index: attempt as usize,
                                }).await;
                                attempt += 1;
                                continue; // 用新 key 重试
                            }
                        }

                        // 2. 立即跳转下一 profile
                        if kind.should_skip_to_next_profile() {
                            self.note_profile_exhausted(&route.profile_id, &kind, retry_after_ms).await;
                            if let Some(next) = self.chain.get(profiles_tried.len()) {
                                self.record_profile_fallback(
                                    &route.profile_id,
                                    &next.0.profile_id,
                                    req.task_id, // ModelRequest 扩展 task_id 供 revert 关联
                                );
                                self.emit_event(LlmFallbackEvent::ProfileFallback {
                                    from_profile: route.profile_id.clone(),
                                    to_profile: next.0.profile_id.clone(),
                                    reason: kind.clone(),
                                }).await;
                            }
                            continue 'profile;
                        }

                        // 3. 退避重试（Transient / RateLimited 且无可用 key）
                        if kind.is_retryable_within_profile()
                            && attempt < self.policy.max_retries_per_profile
                        {
                            let delay = self.compute_backoff(attempt);
                            if delay >= self.policy.max_delay_ms {
                                // 超过 maxDelay → 跳 profile（参考 omp maxDelayMs 设计）
                                self.note_profile_exhausted(&route.profile_id, &kind, retry_after_ms).await;
                                if let Some(next) = self.chain.get(profiles_tried.len()) {
                                    self.record_profile_fallback(
                                        &route.profile_id,
                                        &next.0.profile_id,
                                        req.task_id,
                                    );
                                    self.emit_event(LlmFallbackEvent::ProfileFallback {
                                        from_profile: route.profile_id.clone(),
                                        to_profile: next.0.profile_id.clone(),
                                        reason: kind.clone(),
                                    }).await;
                                }
                                continue 'profile;
                            }
                            sleep(Duration::from_millis(delay)).await;
                            attempt += 1;
                            continue;
                        }

                        // 4. 重试耗尽 → 换下一 profile
                        self.note_profile_exhausted(&route.profile_id, &kind, retry_after_ms).await;
                        if let Some(next) = self.chain.get(profiles_tried.len()) {
                            self.record_profile_fallback(
                                &route.profile_id,
                                &next.0.profile_id,
                                req.task_id,
                            );
                            self.emit_event(LlmFallbackEvent::ProfileFallback {
                                from_profile: route.profile_id.clone(),
                                to_profile: next.0.profile_id.clone(),
                                reason: kind.clone(),
                            }).await;
                        }
                        continue 'profile;
                    }
                }
            }
        }

        // 所有 profile 全部失败
        self.emit_event(LlmFallbackEvent::AllFailed {
            profiles_tried,
            last_error: last_error.clone(),
        }).await;
        Err(anyhow::anyhow!(
            "all model profiles exhausted: {}",
            last_error
        ))
    }
}
```

---

### 4.3.1 Fallback 事件 Sink 可靠性（P1）

**问题**：若用 `Fn` 回调 + `tokio::spawn` fire-and-forget，DB 写入失败会被静默吞掉，集成测试也无法断言事件序列。

**决策**：

| 维度 | 设计 |
|------|------|
| 接口 | `#[async_trait] LlmFallbackEventSink::emit(...) -> Result<()>` |
| 热路径 | `ReliableModelRunner::run()` 内 **await** `emit_event`；**不** `spawn` |
| 失败策略 | **best-effort**：sink 返回 `Err` 时 `tracing::warn!` + 计数指标，**不**改变 LLM 调用结果（可观测性不应拖垮决策） |
| AfterTask revert | `revert_after_task().await` 由 kernel 在 `decide_single_task` 末尾 await，与 decision 同生命周期 |
| 测试 | 提供 `RecordingFallbackEventSink`（内存 `Vec<LlmFallbackEvent>`），M3/M5 断言事件顺序 |
| 生产 | `ModelRunFallbackEventSink` 写 `model_run_attempts` / `model_run_events` |

**禁止**：`emit_blocking` + `tokio::spawn`  detached 写入。

**生产实现骨架**：

```rust
// crates/agentos-storage/src/model_run_fallback_sink.rs（新增）

pub struct ModelRunFallbackEventSink {
    repo: ModelRunsRepo,
    run_id: Uuid,
    task_id: Uuid,
}

#[async_trait]
impl LlmFallbackEventSink for ModelRunFallbackEventSink {
    async fn emit(&self, event: LlmFallbackEvent) -> Result<()> {
        record_fallback_event(&self.repo, self.run_id, self.task_id, &event).await
    }
}

// 测试用
pub struct RecordingFallbackEventSink {
    pub events: Arc<Mutex<Vec<LlmFallbackEvent>>>,
}

#[async_trait]
impl LlmFallbackEventSink for RecordingFallbackEventSink {
    async fn emit(&self, event: LlmFallbackEvent) -> Result<()> {
        self.events.lock().unwrap().push(event);
        Ok(())
    }
}
```

**kernel 接线**（decision 路径 event_sink 非 `None`；judge 路径 v0.2.2 可先 `None`，见 §4.5.2）：

```rust
let event_sink: Arc<dyn LlmFallbackEventSink> =
    Arc::new(ModelRunFallbackEventSink::new(model_runs_repo.clone(), model_run_id, task_id));
```

---

### 4.4 扩展 ProviderKind（P1）

参考 oh-my-pi 多协议 + OpenHuman 单一兼容适配器的折中方案：

```rust
// config.rs 扩展
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// 测试用静态输出
    Static,
    /// OpenAI Chat Completions 兼容（SiliconFlow/Moonshot/DeepSeek/OpenRouter 等）
    #[serde(rename = "openai_compatible")]
    OpenAiCompatible,
    /// Anthropic Messages API 原生格式（claude.ai 直连或 Bedrock 等）
    #[serde(rename = "anthropic_compatible")]
    AnthropicCompatible,
    /// Ollama 本地推理（/api/chat NDJSON）
    Ollama,
}
```

新增 `ProviderDefinition` 字段（可选，向前兼容）：

```rust
pub struct ProviderDefinition {
    pub kind: ProviderKind,
    pub base_url: Option<String>,
    /// 支持单 key 字符串（向前兼容）或数组（凭证池）
    pub api_key_env: Option<ApiKeyEnvSpec>,
    pub timeout_ms: Option<u64>,
    pub max_retries: Option<u32>,
    /// Anthropic 原生：anthropic-version 头（默认 "2023-06-01"）
    pub anthropic_version: Option<String>,
    /// Ollama：是否允许无鉴权（默认 true）
    pub allow_unauthenticated: Option<bool>,
}
```

**新增 Anthropic 适配器骨架**：

```rust
// crates/agentos-provider/src/runners/anthropic_compatible.rs（新增）

pub struct AnthropicCompatibleRunner {
    client: Client,
    route: ResolvedModelRoute,
    credential: ProviderCredential,
    api_version: String,
}

#[async_trait]
impl ModelRunner for AnthropicCompatibleRunner {
    async fn run(&self, req: ModelRequest) -> Result<ModelResult> {
        let url = format!(
            "{}/messages",
            self.route.base_url.as_deref().unwrap_or("https://api.anthropic.com/v1")
                .trim_end_matches('/')
        );
        let body = build_anthropic_messages_body(&self.route, &req);
        let mut request = self.client
            .post(url)
            .header("anthropic-version", &self.api_version)
            .header(CONTENT_TYPE, "application/json")
            .timeout(Duration::from_millis(req.timeout_ms.max(1_000)))
            .json(&body);
        if let ProviderCredential::ApiKey(api_key) | ProviderCredential::Bearer(api_key) = &self.credential {
            request = request.header("x-api-key", api_key);
        }
        let response = request.send().await?;
        let status = response.status();
        let retry_after_ms = parse_retry_after_header(response.headers());
        let raw_body = response.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(LlmCallError::from_http(
                self.route.provider_id.clone(),
                self.route.profile_id.clone(),
                status.as_u16(),
                retry_after_ms,
                raw_body,
            ).into());
        }
        let response: Value = serde_json::from_str(&raw_body)?;
        parse_anthropic_messages_response(response)
    }
}
```

---

### 4.5 kernel_loop 接线（P0 关键改动）

#### 4.5.1 ReliableModelRunner 集成

```rust
// crates/agentos-kernel/src/kernel_loop.rs（修改 decide_single_task）

async fn decide_single_task(
    registry: &ProviderRegistry,
    task: &Task,
    // ... 其他参数
) -> Result<Decision> {
    let task_id = task.id;
    let selection = TaskModelSelection::from_task_input(&task.input_json)?;
    let profile_id = selection.model_profile
        .or_else(|| Some(registry.default_profile_id().to_string()))
        .ok_or_else(|| anyhow!("no model profile configured"))?;

    let primary_route = registry.resolve_profile(&profile_id)?;

    // ★ 用 ReliableModelRunner 替换直接 build_model_runner
    let policy = LlmFallbackPolicy {
        max_retries_per_profile: primary_route.max_retries.unwrap_or(2),
        ..Default::default()
    };

    // 事件 sink：见 §4.3.1
    let model_run_id = Uuid::new_v4();
    let event_sink: Arc<dyn LlmFallbackEventSink> =
        Arc::new(ModelRunFallbackEventSink::new(model_runs_repo.clone(), model_run_id, task_id));

    let runner = ReliableModelRunner::new(
        registry,
        primary_route,
        policy,
        Some(event_sink),
    )?;

    let engine = ModelBackedDecisionEngine::new(Arc::new(runner.clone()));
    let decision_result = engine.decide(build_decision_input(task)).await;

    // ★ AfterTask revert：task 决策完成（成功或失败）后清理 active fallback 状态
    runner.revert_after_task(task_id).await;

    decision_result
}
```

> **说明**：`revert_after_task` 只清理 **active fallback 状态** 并 emit `ProfileReverted`；
> 不改变当前 task 已用 fallback profile 跑完的事实。下一次 task 重新从 YAML primary 解析。
> 它不清理 `ProfileSuppressRegistry`，否则 primary 因配额/限流失败后会在下一 task 立即被再次尝试。
> revert 事件经 `emit_event` await 写入 sink（best-effort），不再 fire-and-forget。
> 这与 omp `cooldown-expiry` 在 worker 场景的等价语义是：**单次 task 可降级，跨 task 默认回到 primary**。

#### 4.5.2 judge_profile 接线

`judge_profile` 已在 `TaskModelSelection::from_task_input`（`selection.rs`）解析，但 **kernel 当前未消费**。v0.2.2 首个 LLM judge 接入点定为 **eval grader 路径**（非 multi-agent reviewer——后者本期仍为规则化 blackboard，不调用 LLM）。

**现有 vs 目标调用链 diff**：

| 路径 | 现有入口（文件:行号） | 现状 | v0.2.2 目标 |
|------|----------------------|------|-------------|
| **Creator 决策** | `kernel_loop.rs:344` `decide_single_task` | `selection.model_profile` → `build_model_runner` → `ModelBackedDecisionEngine::run_model`；`model_runs` 在 L475–502 创建 | `model_profile` → `build_reliable_runner` + `ModelRunFallbackEventSink`；`judge_profile` **不参与** 此路径 |
| **配置解析** | `selection.rs:26` `TaskModelSelection::from_task_input` | 已解析 `model_profile` / `judge_profile` / `executor_profile` | 不变 |
| **Eval Grader（★ judge 接入点）** | `worker/terminal.rs` `decide_eval_gate_for_success` → `terminal.rs:217` `evaluate_success_grade` | 内置启发式打分（`grader: "builtin.success.v1"`），**无 LLM** | 当 task 带 `judge_profile` 且 worker 启用 LLM judge 时，调用 `run_llm_judge`（见下）产出 `GradeSummary`，再喂给 `decide_eval_gate` |
| **Eval Gate 规则** | `eval_gate.rs:84` `decide_eval_gate` | 纯规则：消费 `GradeSummary` + `ReflectionFinding` | **不变**；仅 grade 来源从 heuristic 扩展为 heuristic **或** LLM |
| **Multi-agent Reviewer** | `worker/multi_agent.rs` `execute_serial_multi_agent_plan` | `build_reviewer_*_blackboard_content` 规则输出，**无 LLM** | **v0.2.2 不在此接线**；后续 v0.2.3+ 可选 LLM reviewer |

**目标数据流（eval 路径）**：

```
worker/terminal.rs::finish_direct_success / finish_tool_success
  └─ decide_eval_gate_for_success()
       ├─ [现有] evaluate_success_grade()          ← 无 judge_profile 时保留
       └─ [新增] run_llm_judge()                   ← selection.judge_profile + ReliableModelRunner
            └─ GradeSummary { score_milli, passed, reason_codes, grader: "llm.judge.v1" }
       └─ decide_eval_gate(EvalGateInput { grade: Some(...), ... })
```

**新增 helper**（建议放在 `kernel_loop.rs` 或 `worker/terminal.rs` 旁的新模块 `llm_judge.rs`）：

```rust
// crates/agentos-kernel/src/llm_judge.rs（新增）

pub async fn run_llm_judge(
    registry: &ProviderRegistry,
    selection: &TaskModelSelection,
    task_input_json: &Value,
    output_json: &Value,
    policy: LlmFallbackPolicy,
) -> Result<GradeSummary> {
    let judge_profile_id = selection
        .judge_profile
        .clone()
        .unwrap_or_else(|| registry.default_judge_profile_id().to_string());

    let judge_route = registry.resolve_profile(&judge_profile_id)?;
    let judge_runner = ReliableModelRunner::new(
        registry,
        judge_route,
        policy,
        None, // v0.2.2：judge 路径暂不写 model_run_attempts；后续可传独立 run_id
    )?;

    let request = build_judge_request(task_input_json, output_json, &judge_route);
    let result = judge_runner.run(request).await?;
    parse_judge_grade(&result)
}
```

**`decide_eval_gate_for_success` 改动点**（`worker/terminal.rs`）：

```rust
async fn decide_eval_gate_for_success(/* ... */) -> Result<EvalGateDecision> {
    let selection = TaskModelSelection::from_task_input(task_input_json)?;
    let grade = if self.cfg.enable_llm_judge && selection.judge_profile.is_some() {
        Some(run_llm_judge(
            registry,
            &selection,
            task_input_json,
            output_json,
            registry.fallback_policy(),
        ).await?)
    } else if self.cfg.enable_grader {
        Some(evaluate_success_grade(/* 现有 heuristic 参数 */).into())
    } else {
        None
    };

    decide_eval_gate(EvalGateInput {
        mode: self.cfg.eval_gate_mode,
        grade,
        finding,
        attempts,
        max_retry_attempts: self.cfg.eval_gate_max_retry_attempts,
        max_replan_attempts: self.cfg.eval_gate_max_replan_attempts,
    })
}
```

**WorkerConfig 新增**（与现有 `enable_grader` 并存，默认关闭 LLM judge 以免改变行为）：

```rust
pub enable_llm_judge: bool,  // 默认 false；为 true 且 task 带 judge_profile 时走 LLM
```

**M4 验收**：

- task `input_json._agentos.model.judge_profile = "judge_strong"` 时，eval 路径调用 `judge_strong` profile（可通过 mock runner 断言 request.model）
- 无 `judge_profile` 时仍走 `evaluate_success_grade`，行为与 v0.2.1 一致
- multi-agent reviewer 测试 **不** 要求 LLM judge

#### 4.5.3 全局 Fallback Policy 加载

```yaml
# config/llm/fallback_policy.yaml（新增，可选）
llm_fallback:
  max_retries_per_profile: 2
  base_delay_ms: 500
  max_delay_ms: 8000
  suppress_failed_profile_secs: 3600
  revert_policy: after_task   # never | after_task
```

```rust
// ProviderRegistry::load_from_dir 合并 fallback_policy.yaml
pub fn fallback_policy(&self) -> LlmFallbackPolicy {
    self.fallback_policy.clone().unwrap_or_default()
}
```

`kernel_loop` 构造 runner 时：

```rust
let mut policy = registry.fallback_policy();
policy.max_retries_per_profile = primary_route.max_retries.unwrap_or(policy.max_retries_per_profile);
policy.suppress_registry = registry.shared_suppress_registry(); // 进程单例
```

---

### 4.6 model_runs / model_run_attempts 可观测扩展（P1）

现有 `model_runs` 已在 kernel 中表达“一次 model-backed decision 一条 run 记录”，并由 `create_requested`
、`mark_started`、`mark_completed/mark_failed` 维护状态。fallback 会在一次 decision 内产生多次 attempt；如果直接把
`attempt`、`failure_kind`、`from_profile`、`to_profile` 写入 `model_runs` 单行，会覆盖历史并丢失事件序列。

**决策**：保留 `model_runs` 当前语义；新增子表承载 attempt 和 fallback event。

迁移脚本 `migrations/0014_model_run_attempts.sql`：

```sql
CREATE TABLE IF NOT EXISTS model_run_attempts (
  attempt_id uuid PRIMARY KEY,
  run_id uuid NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
  task_id uuid NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
  attempt_index integer NOT NULL,
  profile_id text NOT NULL,
  provider text NOT NULL,
  model text NOT NULL,
  credential_index integer,
  status text NOT NULL CHECK (status IN ('started', 'succeeded', 'failed', 'skipped')),
  failure_kind text,
  error_message text,
  retry_after_ms bigint,
  started_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz,
  metadata_json jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS model_run_attempts_run_id_idx
ON model_run_attempts (run_id, attempt_index);

CREATE TABLE IF NOT EXISTS model_run_events (
  event_id uuid PRIMARY KEY,
  run_id uuid NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
  task_id uuid NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
  event_type text NOT NULL,
  from_profile text,
  to_profile text,
  failure_kind text,
  payload_json jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS model_run_events_run_id_idx
ON model_run_events (run_id, created_at);
```

`model_runs` 可以只增加摘要字段（可选，不作为事件真相源）：

```sql
ALTER TABLE model_runs ADD COLUMN final_profile text;
ALTER TABLE model_runs ADD COLUMN total_attempts integer NOT NULL DEFAULT 0;
ALTER TABLE model_runs ADD COLUMN fallback_applied boolean NOT NULL DEFAULT false;
```

对应事件写入接口：

```rust
// crates/agentos-storage/src/model_runs_repo.rs（扩展）

pub async fn record_fallback_event(
    repo: &ModelRunsRepo,
    run_id: Uuid,
    task_id: Uuid,
    event: &LlmFallbackEvent,
) -> Result<()> {
    match event {
        LlmFallbackEvent::AttemptStarted { profile_id, attempt } => {
            // INSERT INTO model_run_attempts(status='started')
        }
        LlmFallbackEvent::AttemptFailed { profile_id, attempt, failure_kind, error_message } => {
            // UPDATE model_run_attempts SET status='failed', failure_kind=?, error_message=?
        }
        LlmFallbackEvent::Succeeded { profile_id, total_attempts } => {
            // UPDATE current attempt status='succeeded'
            // UPDATE model_runs SET final_profile=?, total_attempts=?
        }
        LlmFallbackEvent::ProfileFallback { from_profile, to_profile, reason } => {
            // INSERT INTO model_run_events(event_type='profile_fallback', ...)
            // UPDATE model_runs SET fallback_applied=true
        }
        LlmFallbackEvent::ProfileSuppressed { profile_id, until_secs, reason } => {
            // INSERT INTO model_run_events(event_type='profile_suppressed', ...)
        }
        LlmFallbackEvent::ProfileReverted { from_profile, to_profile, task_id } => {
            // INSERT INTO model_run_events(event_type='profile_reverted', ...)
        }
        _ => {}
    }
    Ok(())
}
```

---

### 4.7 YAML 配置完整示例

重构后的配置文件（向前兼容现有格式）。

**全局 fallback 策略**（`config/llm/fallback_policy.yaml`，v1.1 新增）：

```yaml
llm_fallback:
  suppress_failed_profile_secs: 3600
  revert_policy: after_task
```

**Provider / Profile**：

```yaml
# config/llm/providers.yaml
providers:
  static_default:
    kind: static

  siliconflow_default:
    kind: openai_compatible
    base_url: https://api.siliconflow.cn/v1
    api_key_env: SILICONFLOW_API_KEY    # 向前兼容，单 key
    timeout_ms: 30000
    max_retries: 2

  siliconflow_pool:
    kind: openai_compatible
    base_url: https://api.siliconflow.cn/v1
    api_key_env:                          # 新增：凭证池
      - SILICONFLOW_API_KEY
      - SILICONFLOW_API_KEY_BACKUP
    timeout_ms: 30000
    max_retries: 3

  kimi_default:
    kind: openai_compatible
    base_url: https://api.moonshot.cn/v1
    api_key_env: MOONSHOT_API_KEY
    timeout_ms: 60000
    max_retries: 2

  anthropic_default:
    kind: anthropic_compatible            # 新增 kind
    base_url: https://api.anthropic.com/v1
    api_key_env: ANTHROPIC_API_KEY
    anthropic_version: "2023-06-01"
    timeout_ms: 60000

  ollama_local:
    kind: ollama                          # 新增 kind
    base_url: http://localhost:11434
    allow_unauthenticated: true
    timeout_ms: 120000
```

```yaml
# config/llm/model_profiles.yaml
model_profiles:
  # 主力决策 profile
  orchestrator_strong:
    class: llm
    provider_ref: kimi_default
    model: kimi-k2-0711-preview
    temperature_milli: 200
    max_output_tokens: 32768
    fallback:
      - orchestrator_balanced    # 第一备选
      - orchestrator_local       # 最终备选（本地模型）

  orchestrator_balanced:
    class: llm
    provider_ref: siliconflow_pool
    model: Qwen/Qwen3-235B-A22B
    temperature_milli: 300
    max_output_tokens: 16384
    fallback:
      - orchestrator_local

  orchestrator_local:
    class: llm
    provider_ref: ollama_local
    model: qwen2.5:32b
    temperature_milli: 300
    max_output_tokens: 8192
    fallback: []

  # judge/eval 专用 profile
  judge_strong:
    class: llm
    provider_ref: anthropic_default
    model: claude-opus-4-5
    temperature_milli: 0
    max_output_tokens: 4096
    fallback:
      - judge_balanced

  judge_balanced:
    class: llm
    provider_ref: kimi_default
    model: kimi-k2-0711-preview
    temperature_milli: 0
    max_output_tokens: 4096
    fallback: []

  # 快速工具调用 profile
  utility_fast:
    class: llm
    provider_ref: siliconflow_default
    model: Qwen/Qwen3-7B
    temperature_milli: 100
    max_output_tokens: 4096
    fallback:
      - utility_balanced

  utility_balanced:
    class: llm
    provider_ref: siliconflow_pool
    model: Qwen/Qwen3-30B-A3B
    temperature_milli: 100
    max_output_tokens: 8192
    fallback: []
```

---

## 5. 实施路线图

```mermaid
flowchart LR
    subgraph V022["v0.2.2"]
        M1["M1 失败分类\nLlmFailureKind\nagentos-cognition"]
        M2["M2 凭证池\nCredentialPool\nconfig 扩展"]
        M3["M3 ReliableModelRunner\n+ suppress + revert"]
        M4["M4 kernel 接线\ndecide_single_task\nllm_judge eval grader\nrevert_after_task"]
        M5["M5 model_run_attempts/events\n+ suppress/revert 事件"]
    end
    subgraph V023["v0.2.3 可选"]
        M6["M6 Anthropic 适配器\nanthropicCompatible\nkind 扩展"]
        M7["M7 Ollama 适配器\nollama kind"]
    end
    subgraph V03["v0.3+"]
        M8["M8 Auth Gateway\nworker 侧车模式"]
    end

    M1 --> M2 --> M3 --> M4 --> M5
    M3 --> M6
    M6 --> M7
    M4 --> M8
```

| 里程碑 | 目标版本 | 内容 | 预估复杂度 | 价值 |
|--------|----------|------|-----------|------|
| **M1** | v0.2.2 | `LlmFailureKind` + `LlmCallError` + `classify_llm_failure`（含 `is_usage_limit_error`）+ runner typed error | 小（1.5–2 天） | 解锁后续所有重试逻辑 |
| **M2** | v0.2.2 | `CredentialPool`、`ApiKeyEnvSpec` 向前兼容、config 反序列化 | 小（1 天） | 429 凭证轮换 |
| **M3** | v0.2.2 | `ReliableModelRunner` + `ProfileSuppressRegistry` + `build_effective_chain` | 中（3 天） | **P0 核心：fallback 闭环 + 抑制** |
| **M4** | v0.2.2 | `kernel_loop` 集成 + `llm_judge` + eval grader 接线 + `revert_after_task` + `fallback_policy.yaml` | 中（1–2 天） | YAML fallback 真正起作用 + Creator-Verifier 分离 |
| **M5** | v0.2.2 | DB 迁移 + `model_run_attempts/model_run_events` repository（含 suppress/revert 事件） | 小（1–1.5 天） | 可观测性 |
| **M6** | v0.2.3 | `AnthropicCompatibleRunner`（`anthropic_compatible.rs`） | 中（2 天） | 原生 Anthropic 支持 |
| **M7** | v0.2.3 | `OllamaRunner`（`ollama.rs`），本地推理备选 | 小（1 天） | 离线 fallback |
| **M8** | v0.3+ | Worker 侧车模式（预留接口，不修改 worker 配置格式） | 大（后续规划） | 安全边界 |

**v0.2.2 范围（M1–M5）核心工期约 7–9 工作日**，即可完成 P0/P1 全部目标（含 v1.1 三项补强）。M6–M7 不阻塞 v0.2.2 发布。

---

## 6. 与现有代码的兼容性

### 6.1 YAML 向前兼容

- `api_key_env: STRING` 现有格式继续支持，通过 `#[serde(untagged)]` 同时接受字符串和数组
- `fallback_policy.yaml` 为新增可选文件；缺省时 `LlmFallbackPolicy::default()`（`AfterTask` + `suppress_failed_profile_secs: 3600`）
- `ProviderKind` 新增枚举值，旧 `static` / `openai_compatible` 值不变
- `model_profiles.yaml` 增加 `fallback` 字段已存在，无需改动配置文件

### 6.2 `build_model_runner` 向前兼容

`build_model_runner` 保留现有签名，新增 `build_reliable_runner`：

```rust
// runners/mod.rs

/// 已有函数：构造单个 runner（不带 fallback）
pub fn build_model_runner(
    route: &ResolvedModelRoute,
    static_decision_json: Option<Value>,
) -> Result<Box<dyn ModelRunner>, String> { /* 现有实现，只扩展 match 分支 */ }

/// 新增：构造带 fallback 链的可靠 runner
/// kernel_loop 应优先使用此函数
pub fn build_reliable_runner(
    registry: &ProviderRegistry,
    primary_route: ResolvedModelRoute,
    policy: LlmFallbackPolicy,
    event_sink: Option<Arc<dyn LlmFallbackEventSink>>,
) -> Result<Box<dyn ModelRunner>, String> {
    Ok(Box::new(ReliableModelRunner::new(
        registry,
        primary_route,
        policy,
        event_sink,
    )?))
}
```

### 6.3 测试策略

- `M1`：`classify_llm_failure` 单元测试（各 HTTP 状态码 + usage limit 文案表）
- `M1`：provider runner HTTP 错误测试，验证 429/400/403 时保留 status、body、`Retry-After` 并返回 `LlmCallError`
- `M2`：`CredentialPool::rotate` round-robin 测试；无鉴权 provider 返回 `ProviderCredential::None`
- `M3`：`ReliableModelRunner` 集成测试（mock runner 模拟失败）
  - 单 profile 三次 transient → 切到 fallback profile 成功
  - 429 → credential rotate → 成功
  - context overflow → 立即跳 profile
  - profile A 失败后 suppress → 下一 task 链中跳过 A
  - fallback 链递归展开：A → B → C；cycle A → B → A 不死循环
  - `usage_limit_reached` 文案（status=400）→ 分类为 `RateLimited` 并轮换 key
- `M4`：`kernel_loop` 集成测试（`static_runner` 模拟 fallback 场景）
  - fallback 成功后 `revert_after_task` emit `ProfileReverted`
  - `revert_after_task` 不清理 `ProfileSuppressRegistry`
  - `revert_policy: never` 时不 emit revert
  - `judge_profile` + `enable_llm_judge` 时 eval 路径调用 judge profile（mock 断言）
- `M5`：`model_run_attempts/model_run_events` repository 测试；一次 decision 多 attempt 不覆盖历史记录
- `M5`：`RecordingFallbackEventSink` 断言事件顺序；sink DB 失败时 LLM 仍成功返回

---

## 7. 设计决策记录（ADR）

### ADR-001：沿用 YAML 配置层，不改为代码注册

**决策**：保持 `providers.yaml` + `model_profiles.yaml` 声明式配置，不引入 oh-my-pi 式的 `PROVIDER_DESCRIPTORS` 代码注册表。

**理由**：agentos 的部署单元是 worker 实例，配置文件可热更新、可在 CI 中 diff；代码注册适合面向用户的桌面应用。

### ADR-002：不引入 AssistantMessageEventStream，仅预留扩展点

**决策**：本期不实现流式输出（streaming），但在 `ModelRunner` trait 中预留 `run_stream` 签名（返回空 `Err`）。

**理由**：agentos kernel 当前决策模式是同步 JSON envelope，流式对决策层无直接价值；流式优先用于用户可见的对话场景（`agentos-worker` 向前端推送），可作为独立模块后续实现。

### ADR-003：OpenAI-compat 作为默认统一适配器

**决策**：大多数云 API（SiliconFlow、Moonshot、DeepSeek、OpenRouter 等）使用 `openai_compatible` kind，而非为每个厂商写独立适配器。

**理由**：参考 OpenHuman 的实践——一个兼容适配器 + `AuthStyle` 枚举已覆盖绝大多数云 API，降低维护成本。仅对 wire 格式有本质差异的协议（Anthropic Messages、Ollama NDJSON）单独实现。

### ADR-004：ReliableModelRunner 与 DecisionEngine 解耦

**决策**：`ReliableModelRunner` 实现 `ModelRunner` trait，`ModelBackedDecisionEngine` 无需感知 reliable 逻辑。

**理由**：装饰器模式（参考 OpenHuman `Backend → Reliable → Router`），每层职责单一；未来可叠加更多装饰器（如 `CachingModelRunner`）。

### ADR-005：Profile 级 suppress，对齐 omp selector suppress

**决策**：引入 `ProfileSuppressRegistry`，profile 耗尽后写入冷却；构建 fallback 链与遍历链时跳过 suppressed profile。默认冷却 3600s，可通过 `fallback_policy.yaml` 配置。

**理由**：omp `#isRetryFallbackSelectorSuppressed` 已验证可避免 fallback ping-pong；AgentOS 以 profile_id 为粒度更简单，且适合 worker 多 task 共享进程场景。

### ADR-006：usage limit 文案优先于 HTTP 状态码

**决策**：`classify_llm_failure` 先调用 `is_usage_limit_error(body)`，再匹配 status code。覆盖 Codex / Anthropic / Google 等返回 400/403 但 body 含 usage 关键词的场景。

**理由**：omp `isRetryableUpstreamError` 将 usage limit 与 401 同等视为可轮换凭证；仅依赖 429 会误判为 `NonRetryable` 并错误跳过 profile。

### ADR-007：默认 `AfterTask` revert，不做跨 task 会话粘滞

**决策**：`FallbackRevertPolicy` 默认 `AfterTask`；task 结束后 `revert_after_task` 只清理 task 内 active fallback 状态并 emit `ProfileReverted`。不实现 omp 式 `cooldown-expiry` 跨会话恢复 primary（后续可按需增加 `CooldownExpiry`）。

**理由**：AgentOS worker 以 task 为边界，per-task 降级 + 跨 task 回 primary 比长会话 model override 更符合 multi-agent 运维预期；但失败抑制必须按 TTL 独立保留，不能被 revert 清理，否则限流/配额失败会在下一 task 立即复现。

### ADR-008：Fallback 事件 Sink 采用 best-effort await

**决策**：`LlmFallbackEventSink::emit` 返回 `Result<()>`；`ReliableModelRunner` 在 `run()` 与 `revert_after_task` 中 await 写入。sink 失败时记录 warn + 指标，**不** fail LLM 调用。禁止 `tokio::spawn` fire-and-forget。

**理由**：可观测性写入不应拖垮决策主路径；但 await + `Result` 使测试可断言、生产可告警，优于 silent drop。

---

## 8. 关键类型关系图

```
agentos-cognition
├── ModelRunner (trait)
├── ModelRequest / ModelResult
├── LlmFailureKind (新增)
├── LlmCallError (新增：status/body/retry_after/kind)
└── classify_llm_failure (新增)

agentos-provider
├── config
│   ├── ProviderKind (扩展: AnthropicCompatible, Ollama)
│   ├── ProviderDefinition (api_key_env → ApiKeyEnvSpec)
│   └── ModelProfileDefinition (fallback: Vec<String> 已有)
├── registry
│   ├── ProviderRegistry
│   └── build_effective_chain() / fallback chain resolver (新增)
├── selection
│   ├── ResolvedModelRoute (api_key_env_names: Vec<String> 扩展)
│   └── TaskModelSelection (model_profile / judge_profile / executor_profile)
├── credential
│   └── CredentialPool (新增)
├── suppress
│   └── ProfileSuppressRegistry (新增)
└── runners
    ├── mod.rs (build_model_runner 扩展 + build_reliable_runner 新增)
    ├── static_runner.rs (不变)
    ├── openai_compatible.rs (错误处理增强)
    ├── reliable.rs (新增：核心)
    ├── anthropic_compatible.rs (新增)
    └── ollama.rs (新增)

agentos-kernel
├── kernel_loop.rs
│   └── decide_single_task (改用 build_reliable_runner)
├── llm_judge.rs (新增：run_llm_judge)
└── worker/terminal.rs
    └── decide_eval_gate_for_success (enable_llm_judge 时接 judge_profile)

agentos-storage
├── model_runs_repo.rs (保留 model_runs decision 摘要语义，并扩展子表 repository)
├── model_run_fallback_sink.rs (新增：ModelRunFallbackEventSink)
    ├── model_run_attempts (新增：每次 provider attempt)
    └── model_run_events (新增：fallback/suppress/revert 事件)
```

---

## 附录：与参考项目的设计对照

| 设计点 | oh-my-pi 来源 | OpenHuman 来源 | 本方案取舍 |
|--------|--------------|---------------|-----------|
| Fallback 链构建 | `#getRetryFallbackEffectiveChain` | `model_fallbacks` HashMap | 采用 omp 思路：primary + YAML fallback 列表有序合并 |
| 重试装饰器 | `streamSimple` onAuthError | `ReliableProvider` 三重循环 | 采用 OpenHuman 装饰器模式，Rust 实现更自然 |
| 失败分类 | `isRetryableUpstreamError` + `isUsageLimitError` | `is_rate_limited / non_retryable` | 两者合并 + **文案优先** `is_usage_limit_error` |
| 失败 profile 抑制 | `#isRetryFallbackSelectorSuppressed` | 无 | **采用** `ProfileSuppressRegistry`（profile 粒度） |
| Fallback revert | `cooldown-expiry` 会话恢复 primary | 无 | **采用** `AfterTask`（task 边界，默认开启） |
| 凭证轮换 | `AuthStorage` round-robin | `with_api_keys` round-robin | 简化为 `CredentialPool`（无 SQLite，env-only） |
| maxDelayMs 快速跳转 | `retry.maxDelayMs` | `provider_backoff_ms` 上限 | 采用 omp 设计：超过 maxDelay → 跳 profile |
| 角色选模 | `modelRoles` (smol/plan/…) | workload 字段 | 保留 agentos YAML 语义命名（orchestrator/judge/utility） |
| 可观测事件 | omp-rpc 协议事件 | Sentry + 事件总线 | 写入 `model_runs` 表（agentos 已有基础） |
| 多协议 | 40+ 按 api 分发 | 1 个兼容适配器 | 保留 OpenAI-compat 主体 + 按需增加 Anthropic/Ollama |
| Auth Gateway | `auth-gateway` sidecar | 无 | M8 后期规划，本期不实现 |
