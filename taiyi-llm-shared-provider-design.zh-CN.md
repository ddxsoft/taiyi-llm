# taiyi-llm 独立 LLM Provider 模块方案

> 目标：把 zen-agent 与 AgentOS 中重复的 LLM provider 能力抽成独立 Rust 模块，同时保留两个项目已有的 Port、配置模型与运行时语义。

## 1. 文档分析结论

现有三份文档的共同判断是正确的：两个项目可以共享 provider 底层能力，但不应该共享完整 provider 子系统。

可共享的部分集中在 provider 基础设施：

- OpenAI-compatible / Anthropic / Ollama 等协议 HTTP adapter
- 统一请求、响应、tool call、usage 的 wire-level 类型
- HTTP 状态码、响应 body、网络错误到 `LlmFailureKind` 的归一化
- 凭证读取、凭证池、429/401 后轮换
- fallback、retry、profile suppress、revert policy
- 可选的模型目录、能力元数据、成本估算

不应共享的部分属于应用语义：

- AgentOS 的 `ModelRunner`、`ModelRequest`、`ModelResult`
- zen-agent 的 `ChatModelPort`、`ChatCompletionRequest`、`ChatCompletionResult`
- AgentOS 的 YAML role/profile/judge/executor 路由语义
- zen-agent 的 SQLite `ProviderProfile`、trust/readiness/TUI 展示
- 两边的可观测事件落点：AgentOS `model_runs`，zen-agent runtime events

因此，新方案采用“独立共享库 + 双 bridge”的结构：`taiyi-llm` 只提供 LLM provider runtime，不接管两个宿主项目的应用 Port。

## 2. 总体架构

推荐把当前目录作为独立 crate workspace，供两个项目用 path/git 依赖接入：

```text
taiyi-llm/
├── crates/
│   ├── taiyi-llm-core/
│   ├── taiyi-llm-adapters/
│   ├── taiyi-llm-reliable/
│   ├── taiyi-llm-config/
│   └── taiyi-llm-catalog/
└── docs/
```

宿主项目侧只保留 bridge：

```text
tyagent-os/
└── crates/agentos-llm-bridge/
    └── impl ModelRunner using taiyi-llm

zen-agent/
└── crates/zen-agent-llm-bridge/
    └── impl ChatModelPort using taiyi-llm
```

依赖方向必须单向：

```text
AgentOS ModelRunner ──▶ agentos-llm-bridge ──▶ taiyi-llm
zen ChatModelPort ───▶ zen-agent-llm-bridge ─▶ taiyi-llm

taiyi-llm 不依赖 AgentOS，不依赖 zen-agent。
```

## 3. crate 边界

### 3.1 `taiyi-llm-core`

只定义跨项目共享的 LLM 传输契约和错误模型，不包含 AgentOS/zen-agent 字段。

核心类型：

```rust
use futures_core::Stream;
use std::{pin::Pin, sync::Arc, time::Duration};

pub struct LlmRequest {
    pub messages: Vec<LlmMessage>,
    pub system: Option<Vec<LlmContentBlock>>,
    pub tools: Vec<LlmTool>,
    pub response_format: Option<LlmResponseFormat>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub metadata: LlmRequestMetadata,
}

pub enum LlmMessage {
    User { content: Vec<LlmContentBlock> },
    Assistant {
        content: Option<Vec<LlmContentBlock>>,
        tool_calls: Vec<LlmToolCall>,
    },
    Tool {
        tool_call_id: String,
        content: Vec<LlmContentBlock>,
    },
}

pub enum LlmContentBlock {
    Text(String),
    Thinking(String),
    Image { media_type: String, source: LlmImageSource },
}

pub enum LlmImageSource {
    Bytes(bytes::Bytes),
    Url(String),
}

pub struct LlmRequestMetadata {
    pub request_id: Option<String>,
    pub route_id: Option<String>,
    pub timeout_override_ms: Option<u64>,
    pub cancellation: Option<LlmCancellation>,
    pub tags: std::collections::BTreeMap<String, String>,
}

pub struct LlmCancellation {
    // P0 可先不绑定 tokio-util。实现层可以把该字段投影为 CancellationToken。
    pub reason: Option<String>,
}

pub struct LlmResponse {
    pub message: LlmAssistantMessage,
    pub usage: Option<LlmUsage>,
    pub finish_reason: Option<LlmFinishReason>,
    pub raw_provider_response: Option<RawProviderResponse>,
}

pub struct RawProviderResponse {
    pub provider_id: String,
    pub body_excerpt: String,
    pub json: Option<serde_json::Value>,
}

#[async_trait::async_trait]
pub trait LlmDriver: Send + Sync {
    async fn complete(&self, req: LlmRequest) -> Result<LlmResponse, LlmError>;

    fn stream(
        &self,
        req: LlmRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
        Box::pin(futures_util::stream::once(async {
            Err(LlmError::unsupported("streaming is not supported by this driver"))
        }))
    }
}
```

系统提示只保留顶层 `LlmRequest.system`。OpenAI-compatible adapter 负责把它转成 `role=system`
message；Anthropic adapter 负责映射到原生 `system` 字段。`LlmMessage` 不再提供 `System` 变体，避免
bridge 同时传两份 system prompt 时产生优先级歧义。

`Assistant.content = None` 表示 provider wire 格式中的 `content: null`，主要用于只有 tool calls 的
assistant message；`Some(vec![])` 表示显式空内容。adapter 必须区分这两种情况。

`raw_provider_response` 默认只保留截断摘要；完整 JSON 由 feature flag 或运行时 debug 配置控制，避免生产路径默认保存敏感响应体。

错误必须是 typed error，不能只传 `anyhow` 字符串：

```rust
#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("llm call failed: kind={kind:?}, provider={provider_id:?}, model={model:?}, status={status:?}")]
    Provider {
        kind: LlmFailureKind,
        provider_id: Option<String>,
        model: Option<String>,
        status: Option<u16>,
        body_excerpt: Option<String>,
        retry_after_ms: Option<u64>,
        #[source]
        source: Option<Box<dyn std::error::Error + Send + Sync + 'static>>,
    },

    #[error("llm feature is unsupported: {message}")]
    Unsupported { message: String },

    #[error("llm request was cancelled: {message}")]
    Cancelled { message: String },
}

pub enum LlmFailureKind {
    AuthMissing,
    AuthRejected,
    RateLimited { retry_after_ms: Option<u64> },
    ContextOverflow,
    Transient,
    ProviderOverloaded,
    InvalidRequest,
    UnsupportedFeature,
    NonRetryable,
}
```

`LlmError` 的公共 API 不暴露 `anyhow::Error`。应用 bridge 如果需要转成 `anyhow`，应在宿主项目边界完成。
transport 层错误可以通过标准 `source` 链保留，例如 `reqwest::Error`。

### 3.2 `taiyi-llm-adapters`

负责协议适配和 HTTP 调用：

- `OpenAiCompatibleDriver`
- `AnthropicDriver`
- `OllamaDriver`
- `StaticDriver`，用于测试、离线 fallback、AgentOS static provider

adapter 输入统一是 `LlmRequest`，输出统一是 `LlmResponse`。每个 adapter 内部做协议映射：

- OpenAI-compatible：`POST /chat/completions`
- Anthropic：`POST /v1/messages`
- Ollama：`POST /api/chat`，流式 NDJSON 可选

adapter 的错误处理必须显式读取：

- HTTP status
- `Retry-After` header
- provider error body
- reqwest timeout / connect / decode error

然后调用 `classify_llm_failure(status, headers, body, transport_error)` 生成 `LlmError`。

### 3.3 `taiyi-llm-reliable`

把 AgentOS `ReliableModelRunner` 和 zen-agent `FallbackChatModel` 统一成一套装饰器。

核心结构：

```rust
pub struct ReliableLlmDriver {
    chain: Vec<LlmRoute>,
    factory: Arc<dyn LlmDriverFactory>,
    credential_store: Arc<dyn CredentialStore>,
    policy: LlmFallbackPolicy,
    suppress: Arc<ProfileSuppressRegistry>,
    event_sink: Option<Arc<dyn LlmFallbackEventSink>>,
}

pub struct LlmRoute {
    pub id: String,
    pub provider: LlmProviderConfig,
    pub profile: LlmProfileConfig,
    pub credential_refs: Vec<CredentialRef>,
}

#[async_trait::async_trait]
pub trait LlmDriverFactory: Send + Sync {
    async fn build(
        &self,
        route: &LlmRoute,
        credential: ProviderCredential,
    ) -> Result<Arc<dyn LlmDriver>, LlmError>;
}

pub struct LlmFallbackPolicy {
    pub max_retries_per_route: u32,
    pub base_delay_ms: u64,
    pub max_delay_ms: u64,
    pub suppress_failed_route_ms: u64,
    pub revert_policy: FallbackRevertPolicy,
    pub fallback_on_invalid_request: bool,
}

pub enum FallbackRevertPolicy {
    Never,
    AfterRequest,
    AfterTask,
    AfterSession,
}

pub struct ProfileSuppressRegistry {
    // 实现建议：DashMap 或 RwLock<HashMap>；key 为 route/profile id。
    // P0 只要求进程内 TTL suppress，不要求跨进程持久化。
}
```

行为规则：

- `Transient` / `ProviderOverloaded`：同 profile 内退避重试
- `RateLimited`：优先轮换凭证；凭证耗尽后 fallback profile
- `AuthRejected`：轮换凭证；无可用凭证则 fallback profile
- `ContextOverflow`：直接跳到更大上下文 profile
- `InvalidRequest` / `UnsupportedFeature`：不重试，按策略决定是否 fallback
- profile 耗尽后写入 suppress TTL，避免下一次 task 立即踩同一个失败 profile
- task/session 结束时支持 `revert_policy`

事件 sink 采用 await + best-effort：

```rust
#[async_trait::async_trait]
pub trait LlmFallbackEventSink: Send + Sync {
    async fn emit(&self, event: LlmFallbackEvent) -> Result<(), LlmEventSinkError>;
}

#[derive(Debug, thiserror::Error)]
#[error("llm fallback event sink failed: {message}")]
pub struct LlmEventSinkError {
    pub message: String,
}
```

sink 写入失败不能导致 LLM 调用失败，但必须可测试、可记录 warn。默认实现策略是：热路径 await
`emit()`，如果返回错误则 `warn!` 后继续；禁止 `tokio::spawn` fire-and-forget。需要异步缓冲时，可以单独实现
bounded-channel sink，但事件顺序和丢弃策略必须在该 sink 内声明。

### 3.4 `taiyi-llm-config`

提供可选配置层，不强制两个项目使用同一种存储。

共享 runtime config：

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmProviderKind {
    Static,
    OpenAiCompatible,
    Anthropic,
    Ollama,
}

pub struct LlmProviderConfig {
    pub id: String,
    pub kind: LlmProviderKind,
    pub base_url: Option<String>,
    pub api_key_env: Vec<String>,
    pub timeout_ms: Option<u64>,
    pub headers: BTreeMap<String, String>,
}

pub struct LlmProfileConfig {
    pub id: String,
    pub provider_id: String,
    pub model: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub capabilities: LlmCapabilities,
    pub fallback: Vec<String>,
}

pub struct LlmCapabilities {
    pub max_context_tokens: Option<u32>,
    pub max_output_tokens: Option<u32>,
    pub supports_tools: bool,
    pub supports_streaming: bool,
    pub supports_reasoning: bool,
    pub supports_images: bool,
    pub response_formats: Vec<LlmResponseFormat>,
}
```

AgentOS 可以从 YAML 投影到这组 config；zen-agent 可以从 SQLite `ProviderProfile` 投影到这组 config。共享库不关心原始配置来自哪里。

### 3.5 `taiyi-llm-catalog`

可选能力，不阻塞 P0：

- 模型上下文窗口
- tool calling 支持
- streaming 支持
- reasoning/thinking 支持
- 输入/输出 token 价格
- 默认 provider kind 和模型别名

zen-agent 可以优先使用它做 TUI 展示、预算控制；AgentOS 可以用它做 profile 校验和 cost metering。

## 4. Bridge 设计

### 4.1 AgentOS bridge

AgentOS bridge 的职责是把应用决策请求映射到共享传输请求：

```text
ModelRequest
  ├─ system_prompt       ─▶ LlmRequest.system
  ├─ messages/task input ─▶ LlmRequest.messages
  ├─ response JSON       ─▶ LlmRequest.response_format = JsonObject
  ├─ temperature         ─▶ LlmRequest.temperature
  └─ max_output_tokens   ─▶ LlmRequest.max_tokens
```

返回时：

```text
LlmResponse.message.text ─▶ ModelResult.text
LlmResponse.usage        ─▶ ModelResult.usage
JSON parse               ─▶ AgentOS bridge 内完成
```

AgentOS 特有逻辑继续留在 AgentOS：

- `_agentos.model` envelope
- `model_profile` / `judge_profile` / `executor_profile`
- `model_runs` / `model_run_attempts` / `model_run_events`
- eval grader 的 judge profile 接线
- AfterTask revert 的任务边界

### 4.2 zen-agent bridge

zen-agent bridge 的职责是保持 `ChatModelPort` 不变或最小扩展：

```text
ChatCompletionRequest
  ├─ messages  ─▶ LlmRequest.messages
  ├─ tools     ─▶ LlmRequest.tools
  └─ stream    ─▶ LlmDriver::stream(req)
```

返回时：

```text
LlmResponse.message.tool_calls ─▶ ChatCompletionResult::ToolCalls
LlmResponse.message.text       ─▶ ChatCompletionResult::FinalAssistantMessage
LlmError                       ─▶ NormalizedProviderError 或新的 typed error
```

zen-agent 特有逻辑继续留在 zen-agent：

- `ProviderProfile`、trust、readiness、allowed_models
- TUI provider 状态展示
- runtime events
- 用户会话级 streaming 展示
- budget / approval / execution loop 语义

## 5. Streaming 策略

共享层应支持 streaming，但不能要求 AgentOS 立即使用。

设计原则：

- `complete()` 是 P0 必须稳定的同步完成接口
- `stream()` 返回 `Stream<Item = Result<LlmStreamEvent, LlmError>>`，是 zen-agent 优先使用的扩展接口
- streaming event 类型放在 `taiyi-llm-core`
- AgentOS bridge 可以只调用 `complete()`
- 调用方 drop stream 即表示取消；adapter 必须停止读取响应体并释放底层 HTTP 请求
- per-request timeout 通过 `LlmRequestMetadata.timeout_override_ms` 覆盖 provider 默认超时

建议事件：

```rust
pub enum LlmStreamEvent {
    MessageStart,
    TextDelta(String),
    ThinkingDelta(String),
    ToolCallStart { id: String, name: String },
    ToolCallArgumentsDelta { id: String, delta: String },
    ToolCallEnd { id: String },
    Usage(LlmUsage),
    MessageEnd { finish_reason: Option<LlmFinishReason> },
}
```

这能覆盖 zen-agent TUI 的实时输出，也不会污染 AgentOS 当前同步 JSON decision 路径。

## 6. 凭证与安全

共享库只接收凭证引用或凭证解析接口，不直接绑定某个项目的配置文件：

```rust
#[async_trait::async_trait]
pub trait CredentialStore: Send + Sync {
    async fn resolve(&self, refs: &[CredentialRef]) -> Result<CredentialPool, LlmError>;
}

pub enum CredentialRef {
    Env { name: String },
    InlineSecret { id: String },
    None,
}

pub enum ProviderCredential {
    BearerToken(zeroize::Zeroizing<String>),
    ApiKeyHeader {
        header_name: String,
        value: zeroize::Zeroizing<String>,
    },
    None,
}

pub struct CredentialPool {
    credentials: Arc<Vec<ProviderCredential>>,
    next_index: std::sync::atomic::AtomicUsize,
}

impl CredentialPool {
    pub fn current(&self) -> Option<&ProviderCredential>;
    pub fn rotate_after_failure(&self) -> Option<&ProviderCredential>;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}
```

P0 支持：

- 环境变量 API key
- 多 key round-robin
- 429/401 后 rotate
- 无鉴权 provider，如 Ollama local

并发语义：`CredentialPool` 的轮换索引用 `AtomicUsize`，多请求并发遇到 429/401 时允许无锁推进到下一个 key。
P0 不实现 key 租约或全局熔断；如果某个 key 被判定长期不可用，由 `ReliableLlmDriver` 通过 route suppress 或后续
credential suppress 扩展处理。

P1 建议：

- API key 使用 `zeroize::Zeroizing<String>`
- 日志和错误里只出现 key ref，不出现 key value
- `body_excerpt` 截断，避免 provider 回显敏感请求

## 7. 可观测性

共享层只发事件，不决定事件写到哪里。

事件类型：

```rust
pub enum LlmFallbackEvent {
    AttemptStarted { route_id: String, attempt: u32 },
    AttemptSucceeded { route_id: String, attempt: u32, usage: Option<LlmUsage> },
    AttemptFailed { route_id: String, attempt: u32, kind: LlmFailureKind },
    CredentialRotated { route_id: String, from_index: usize, to_index: usize },
    ProfileFallback { from_route_id: String, to_route_id: String, reason: LlmFailureKind },
    ProfileSuppressed { route_id: String, until_unix_ms: i64, reason: LlmFailureKind },
    ProfileReverted { from_route_id: String, to_route_id: String },
}
```

AgentOS sink 写入 `model_run_attempts/model_run_events`；zen-agent sink 转成 runtime events 和 TUI 状态。

## 8. 实施路线

### P0：共享核心可用

1. 建立 Rust workspace 与 crate 骨架。
2. 定义 `taiyi-llm-core` 的 request/response/tool/error 类型。
3. 从 zen-agent 抽取 OpenAI-compatible adapter，改造成 `LlmDriver`。
4. 从 zen-agent 抽取 Anthropic adapter，改造成 `LlmDriver`。
5. 增加 `StaticDriver` 与错误分类单元测试。

### P1：AgentOS 接入

1. AgentOS 新增 bridge crate。
2. `ModelRequest` 映射为 `LlmRequest`，保留 JSON response format。
3. AgentOS `OpenAiCompatibleRunner` 改为调用共享 driver。
4. `LlmError.kind` 映射到 AgentOS 现有/计划中的 `LlmFailureKind`。

### P2：可靠性层统一

1. 实现 `ReliableLlmDriver`。
2. 实现 `CredentialPool`、profile suppress、retry/backoff。
3. AgentOS 用 `ReliableLlmDriver` 替代本地 `ReliableModelRunner` 实现。
4. zen-agent 用 `ReliableLlmDriver` 替代本地 `FallbackChatModel` 实现。

### P3：zen-agent streaming 与高级能力

1. 扩展 zen-agent bridge 支持 `stream()`。
2. 接入 thinking/tool-call stream event。
3. 引入 `taiyi-llm-catalog` 做能力展示、成本估算、预算控制。

### P4：配置与发布稳定化

1. `taiyi-llm-config` 支持 YAML registry。
2. AgentOS YAML 和 zen-agent SQLite 都投影到共享 runtime config。
3. 独立 semver，两个项目 pin 同一 tag。
4. 建立 adapter contract tests，避免两个宿主项目重复测 HTTP 协议细节。

版本维护策略：

- `taiyi-llm` 只维护共享 crates，不维护宿主项目的 bridge crate。
- `agentos-llm-bridge` 放在 AgentOS repo，由 AgentOS 跟随自身发布节奏维护。
- `zen-agent-llm-bridge` 放在 zen-agent repo，由 zen-agent 跟随自身发布节奏维护。
- `taiyi-llm` breaking change 必须走 semver major，并提供 migration notes。
- 两个宿主项目应 pin 到同一个 `taiyi-llm` git tag；升级时先更新 bridge，再更新应用接线。

## 9. 推荐决策

最终推荐方案：

- `taiyi-llm` 做独立 workspace / 独立 git repo。
- 共享层只定义 `LlmDriver`，不定义 `ModelRunner` 或 `ChatModelPort`。
- HTTP adapter 以 zen-agent 现有实现为抽取基线。
- fallback/retry/suppress 以 AgentOS v0.2.2 设计为行为基线。
- 配置层只提供 runtime config 和 YAML helper，不接管 zen-agent SQLite。
- streaming 在共享层定义，AgentOS 暂不用，zen-agent 优先接。

这个方案能最大化复用重复代码，同时避免把两个项目的应用语义绑死在同一个 provider 子系统里。
