# taiyi-llm-shared-provider-design 审评报告

> 审评对象：`taiyi-llm-shared-provider-design.zh-CN.md`
> 审评日期：2026-05-31

---

## 总体评价

文档结构清晰，核心判断正确：**共享 provider 基础设施、不共享应用语义**。依赖方向单向、Bridge 模式合理、P0-P4 分级合理。以下按类别列出需要关注的问题。

---

## 一、API 设计问题（高优先级）

### 1. `stream()` 参数设计不惯用

文档中：

```rust
async fn stream(
    &self,
    req: LlmRequest,
    sink: Box<dyn LlmStreamSink>,
) -> Result<(), LlmError>
```

**问题**：将 sink 作为入参是 callback 风格，在 async Rust 中会面临：

- 调用者无法做 backpressure 控制
- 无法中途取消（没有返回 handle）
- `Box<dyn Trait>` 生命周期标注复杂，与 `async_trait` 配合有坑

**建议**：改为返回 `Stream`：

```rust
fn stream(
    &self,
    req: LlmRequest,
) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send>>;
```

或通过 channel 推送事件，调用侧持有 receiver 句柄，方便取消。

---

### 2. `LlmError.source` 混用 `Arc<anyhow::Error>`

```rust
pub source: Option<Arc<anyhow::Error>>,
```

**问题**：

- `Arc<anyhow::Error>` 不符合 `std::error::Error::source()` 的标准链接口
- `thiserror` 无法自动处理这种 source
- 整个 crate 声称是 typed error，又引入 `anyhow` 作为底层，语义矛盾

**建议**：改为 `Box<dyn std::error::Error + Send + Sync + 'static>`，或在 `LlmError` 内部用 `thiserror` 定义，source 只保留 transport 层错误（如 `reqwest::Error`）。

---

### 3. `LlmRequest.system` 与 `LlmMessage::System` 双轨冲突

`LlmRequest` 同时有：

- `system: Option<String>` 顶层字段
- `messages: Vec<LlmMessage>` 里可以放 `LlmMessage::System { content }`

**问题**：哪个优先？两者同时存在时如何处理？Anthropic API 有独立的 `system` 字段，OpenAI 用 `messages[0].role=system`，映射规则需明确。

**建议**：明确文档约定（如"顶层 system 优先，adapter 内合并"），或删除其中一个，只保留 `LlmMessage::System`。

---

### 4. `LlmMessage::Assistant.content` 应可为空

```rust
Assistant {
    content: Vec<LlmContentBlock>,
    tool_calls: Vec<LlmToolCall>,
},
```

**问题**：OpenAI 规范允许 assistant message `content: null` 且只有 `tool_calls`。当前设计若 `content` 为空 Vec，序列化时可能出错（各 adapter 行为不一致）。

**建议**：改为 `content: Option<Vec<LlmContentBlock>>`，或加说明空 Vec 的语义等价 null。

---

## 二、类型定义不完整（中优先级）

以下类型在文档中被引用但未定义，会导致实现时产生分歧：

| 引用位置 | 未定义类型 |
|---------|-----------|
| `ReliableLlmDriver` | `LlmRoute`、`LlmDriverFactory`、`LlmFallbackPolicy`、`ProfileSuppressRegistry` |
| `CredentialStore` | `CredentialRef`、`CredentialPool` |
| `LlmRequest` | `LlmRequestMetadata` |
| `LlmProfileConfig` | `LlmCapabilities` |

建议在设计文档中至少列出这些类型的字段概览，避免实现阶段各自定义不兼容的版本。

---

## 三、缺失的设计考量

### 5. 无取消（Cancellation）机制

文档没有提到如何取消正在进行的 LLM 请求。对于 streaming 场景（用户中断、超时、任务取消）这是必须的。

**建议**：`stream()` 返回可 abort 的 handle，或通过 `CancellationToken`（tokio-util）传入。

---

### 6. 无 per-request 超时覆盖

`LlmProviderConfig` 有 `timeout_ms`，但 `LlmRequest` 没有 per-request 超时覆盖能力。某些请求（如 reasoning 模型）需要更长超时。

**建议**：`LlmRequestMetadata` 或 `LlmRequest` 增加 `timeout_override_ms: Option<u64>`。

---

### 7. 凭证轮换的线程安全与并发语义未明

`ReliableLlmDriver` 中凭证轮换依赖 `CredentialPool`，但文档没有说明：

- 并发请求同时触发 429 时如何协调（避免同时轮换到同一 key）
- `CredentialPool` 是否需要 `Mutex` / `RwLock` / atomic 计数器

这是高并发场景下的正确性问题，建议在设计文档中明确。

---

### 8. 版本兼容与 Bridge 同步更新策略缺失

文档第 9 节推荐 `taiyi-llm` 做独立 git repo + semver，但没有说明：

- `taiyi-llm` 发生 breaking change 时，两个宿主项目如何协调升级
- Bridge crate 由谁维护（taiyi-llm repo 还是各宿主 repo）
- 是否需要 `taiyi-llm` 提供兼容层或 migration guide

这是长期可维护性的关键问题。

---

## 四、局部建议（低优先级）

### 9. `LlmContentBlock::Image` 内联 `Vec<u8>` 有内存隐患

对大图像，内联字节数组会造成内存拷贝和序列化开销。建议支持 URL 形式：

```rust
Image { media_type: String, source: ImageSource },
// ImageSource::Bytes(Bytes) | ImageSource::Url(String)
```

---

### 10. `raw_provider_response` 建议明确语义

```rust
pub raw_provider_response: Option<serde_json::Value>,
```

这个字段仅用于调试还是生产必需？建议加 `#[cfg(debug_assertions)]` 或 feature flag `raw-response`，避免默认在生产环境保留完整响应体（有内存/安全隐患）。

---

### 11. Event sink 的"best-effort"语义需落地说明

文档说"sink 写入失败不能导致 LLM 调用失败，但必须可测试、可记录 warn"，但没有说明实现方式。

**建议**：明确是 `tokio::spawn` fire-and-forget、`try_send` 到 bounded channel、还是同步 `warn!` 后继续，不同方式对事件顺序和丢失率有不同保证。

---

## 五、总结

| 类别 | 数量 | 建议优先级 |
|------|------|-----------|
| API 设计问题 | 4 项 | 高，影响跨项目接口稳定性 |
| 类型定义不完整 | 1 组（多个类型） | 中，实现前需补全 |
| 缺失设计考量 | 4 项 | 中，P1/P2 实现前需决策 |
| 局部建议 | 3 项 | 低，可后续迭代 |

**最需要在文档中落地的两点**：

1. **Streaming 接口**：从 sink callback 改为 `Stream` 返回值，或明确解释为何选择 sink 模式
2. **缺失类型补全**：`LlmRoute`、`LlmFallbackPolicy`、`CredentialPool` 等类型至少给出字段草案，否则 P2 实现时两个项目会各自解读
