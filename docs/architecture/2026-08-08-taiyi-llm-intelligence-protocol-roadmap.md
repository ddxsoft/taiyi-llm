# Taiyi LLM Intelligence Protocol Roadmap

> 日期：2026-08-08
> 状态：Proposed
> 适用范围：`taiyi-llm` v0.5 及后续版本
> 基线版本：v0.4 Catalog And Cost Metadata
> 文档性质：战略路线与版本边界建议，不等同于已批准的实现计划

## 1. 执行摘要

`taiyi-llm` 已经完成从共享 provider contract 到 streaming、reliability、catalog、capability validation、cost estimation 和 deterministic route selection 的基础建设。下一阶段不应继续只以“接入更多 provider”为主，也不应立即扩张为包含账号、市场、计费和宿主业务规则的通用网关。

建议将长期定位从“共享 LLM provider runtime”逐步推进为：

> Taiyi 生态中的可观测、可评测、可路由、可组合、可治理的智能执行协议层。

推荐采用“证据驱动演进为主线、模型组合受控试验为支线”的推进方式：

1. v0.5 建立统一遥测与离线评测基础，使模型选择有可比较的运行证据。
2. v0.6 建立可解释、可回放、可 Shadow 验证的策略路由。
3. v0.7 在严格预算和副作用边界内产品化模型组合。
4. v0.8 在真实运行证据基础上建设联邦治理与生产级控制面。

该顺序的核心理由是：模型组合不是天然优于单模型。组合收益取决于任务类型、模型差异、采样多样性、裁决机制、延迟和成本约束。`taiyi-llm` 应通过评测和运行证据证明收益，而不是预设组合必然有效。

## 2. 背景与战略判断

参考材料提出了以下行业判断：

- 智能能力可能从单一旗舰模型转向多模型、多提供商和动态组合。
- 模型网络的竞争焦点可能从“拥有最强单模型”转向“拥有更有效的路由与合成策略”。
- 不同模型、不同采样路径和不同数据来源的错误存在差异，适当组合可能提高结果质量。
- 企业采购智能的方式可能从选择单一模型，转向选择满足质量、成本、延迟、安全和部署约束的执行策略。

这些判断与 `taiyi-llm` 当前能力方向一致，但需要转化为可验证的工程命题：

- 对哪些任务，组合相对单模型有显著收益？
- 在质量相同的前提下，路由是否可以降低成本或延迟？
- 在预算相同的前提下，组合是否可以提高任务成功率？
- 组合中的错误是否具有足够多样性，还是会形成相关性失败？
- 裁判或 synthesizer 是否会引入新的偏差和单点失败？
- 当模型执行包含工具调用时，如何避免候选模型产生重复或冲突的外部副作用？

因此，下一阶段的关键不是简单增加模型数量，而是建立从观测、评测、决策到执行的完整证据闭环。

## 3. 当前基线

### 3.1 已交付能力

截至 v0.4，`taiyi-llm` 已具备：

- `taiyi-llm-core`
  - `LlmDriver`
  - request/response/tool/stream contract
  - provider-neutral error contract
- `taiyi-llm-adapters`
  - OpenAI-compatible adapter
  - Anthropic adapter
  - non-streaming and streaming behavior
  - provider error classification
- `taiyi-llm-reliable`
  - retry
  - fallback
  - credential rotation
  - in-process suppress
  - fallback event contract
- `taiyi-llm-config`
  - provider/profile/route runtime configuration
  - capability and fallback validation
- `taiyi-llm-catalog`
  - provider/model catalog
  - capability validation
  - static cost metadata
  - single-request cost estimation
  - deterministic route filtering and cost ordering

当前 workspace 验证基线为 `cargo test --workspace -q` 全部通过。

### 3.2 宿主消费现状

- zen-agent 已消费 catalog capability validation、cost estimation 和 static route selection helper。
- AgentOS 已消费 catalog identity 与 capability validation，动态成本和路由消费仍较有限。
- 两个宿主仍各自拥有 port、profile/store、runtime event、UI 和业务策略语义，符合既有 bridge 边界。

### 3.3 主要缺口

当前实现距离动态模型网络主要缺少：

1. 统一的 route attempt、latency、TTFT、usage、cost、success 和 failure 遥测契约。
2. 可按任务分类、可回放的质量评测与基准比较能力。
3. 基于实时或历史证据的策略路由。
4. 并行候选生成、裁决和结果合成能力。
5. 组合预算、取消、部分失败和工具副作用安全边界。
6. 跨进程健康状态、熔断、catalog 更新和治理控制面。

## 4. 方案选择

### 4.1 方案 A：证据驱动演进

顺序：遥测与评测 → 策略路由 → 模型组合 → 治理。

优点：

- 每个新策略都有可验证的质量、成本和延迟证据。
- 与现有稳定 contract 和宿主 bridge 边界兼容。
- 支持 Shadow、回放和渐进启用，回滚风险较低。
- 可以识别组合无收益或负收益的任务类型。

代价：

- 模型组合能力不会在第一个版本直接产品化。
- 需要先投入遥测 schema、数据集和 scorer 建设。

### 4.2 方案 B：模型组合优先

顺序：Best-of-N / Panel + Judge → 运行验证 → 补充遥测和治理。

优点：

- 能较快验证多模型组合的潜在上限。
- 容易形成有差异化的演示和实验结果。

风险：

- 没有稳定评测时，难以判断提升来自组合还是提示、采样和裁判偏差。
- 并行调用可能快速放大成本、延迟和限流风险。
- 工具调用、streaming 和取消语义容易在共享 contract 中过早固化。

### 4.3 方案 C：生产治理优先

顺序：跨进程健康、circuit breaker、远程凭证、配额和网关 → 动态路由。

优点：

- 直接增强企业生产环境的稳定性和管理能力。
- 对多进程、多租户和集中网关部署有明确价值。

风险：

- 容易在缺少真实路由数据前过度设计控制面。
- 会提前引入账号、租户、存储和安全生命周期等重型边界。
- 不能直接形成 `taiyi-llm` 在智能选择与组合方面的差异化。

### 4.4 推荐决策

采用方案 A 作为正式版本主线，同时允许方案 B 以实验模块运行：

- 主线 contract 必须先满足可观测、可评测、可解释和可回滚。
- 组合试验不得直接扩张 `LlmDriver` 的稳定 API。
- 组合试验通过预先定义的质量—成本—延迟 gate 后，才可进入 v0.7 public contract。
- 方案 C 中的 circuit breaker 等能力可在遥测 contract 稳定后提前设计，但 remote vault、OAuth、marketplace 和多租户治理继续后置。

## 5. 目标架构

```text
Host request and policy
  -> host bridge
  -> capability and hard-constraint filter
  -> route decision
       -> single route
       -> fallback chain
       -> cascade
       -> best-of-N
       -> panel + synthesizer
  -> provider drivers
  -> normalized response / stream events
  -> execution evidence
  -> host-owned persistence, accounting, UI and workflow

Offline evaluation
  <- replayable execution evidence
  <- task datasets and scorers
  -> routing policy comparison
  -> composition acceptance evidence
```

建议逐步形成以下共享模块。具体 crate 切分应在对应版本设计阶段确认：

| 能力 | 建议边界 | 主要职责 |
| --- | --- | --- |
| Observation | `taiyi-llm-observe` 或 core-compatible event contract | provider-neutral execution events、trace 关联、bounded diagnostics |
| Evaluation | `taiyi-llm-eval` | dataset、task label、scorer、replay、benchmark report |
| Routing | `taiyi-llm-router` | candidate scoring、decision evidence、Shadow 和 deterministic replay |
| Composition | `taiyi-llm-compose` | execution plan、并行 fan-out、裁决、合成、预算和取消 |
| Governance | 独立 service 或明确 persistence adapter | health state、circuit breaker、signed catalog、quota 和 credential governance |

## 6. v0.5：Observability And Evaluation Foundation

### 6.1 目标

建立所有后续动态路由和模型组合所依赖的证据基础。在缺少 v0.5 证据前，不产品化 live ranking 或自动模型组合。

### 6.2 主要交付

统一执行事件契约，至少覆盖：

- execution id、parent execution id、request id。
- route id、provider id、model id。
- route selected、attempt started、first token、attempt completed、attempt failed、attempt cancelled。
- 总耗时、首 token 延迟、重试次数和 stream phase。
- input/output/total usage 与已知的细分 usage。
- advisory cost estimate、currency、price effective date 和 source。
- stable failure kind、HTTP status、retry-after 和 bounded diagnostic code。
- routing/composition policy id、policy version 和 decision digest。

离线评测能力至少覆盖：

- 任务数据集和任务类别。
- exact-match、schema validation、tool-call validation 等确定性 scorer。
- 可插拔人工或模型 scorer，但必须记录 scorer 身份和版本。
- 单模型、fallback、候选 route 的质量—成本—延迟比较。
- 基于历史 execution evidence 的 deterministic replay。
- 结果报告中的置信区间、样本量和失败分类。

### 6.3 Public Contract 原则

- 遥测 sink 失败默认不得破坏 LLM 主路径，除非调用方明确启用 required-audit 模式。
- event payload 必须 bounded、可序列化、可版本化。
- 共享事件不得包含 credential、完整 prompt、完整 response 或宿主用户身份。
- 宿主决定事件保存位置、保留时间、租户语义和 UI 展示。
- quality score 不进入 `taiyi-llm-catalog` 静态模型定义；它属于有数据集、时间窗和 scorer 上下文的运行证据。

### 6.4 Non-Goals

- 不做自动 live ranking。
- 不做多模型并行生产调用。
- 不做远程 credential vault。
- 不定义宿主数据库 schema 或 dashboard。
- 不把模型 scorer 的结果视为绝对真值。

### 6.5 Release Gate

- complete 和 stream 主路径均产生一致的生命周期证据。
- retry/fallback 的每个 attempt 可关联到同一 logical execution。
- 所有 event contract 有 secret/redaction、bounded-field 和 serialization tests。
- 至少一个 AgentOS 场景和一个 zen-agent 场景可以消费共享事件。
- 至少一套任务集能比较单模型、fallback route 和静态成本路由。
- 关闭遥测后不得改变 v0.4 行为。

## 7. v0.6：Policy Routing

### 7.1 目标

在 catalog 静态过滤基础上，引入任务级、证据驱动且可解释的 route decision，同时保持宿主业务策略所有权。

### 7.2 推荐决策流程

```text
Capability filter
  -> privacy/locality and host hard constraints
  -> budget and latency constraints
  -> task-specific historical evidence
  -> deterministic candidate scoring
  -> route decision + decision evidence
```

### 7.3 主要契约

- `RoutingContext`
  - task class
  - required capabilities
  - maximum advisory cost
  - latency objective
  - locality/privacy requirement
  - caller-provided policy tags
- `RouteCandidate`
  - catalog identity
  - capability validation
  - static cost metadata
  - bounded evidence summary
- `RouteDecision`
  - selected route or route chain
  - rejected candidates and stable reasons
  - strategy/version/digest
  - evidence window identity
- `RouteScorer`
  - provider-neutral scoring extension point
  - deterministic inputs and outputs

### 7.4 Rollout

1. Offline replay：仅比较历史数据。
2. Shadow：计算新决策，但仍执行旧路线。
3. Bounded adopter：仅对已登记任务类型启用。
4. Default opt-in：调用方主动选择策略。
5. Default policy：只有在跨宿主证据充分后考虑。

### 7.5 边界

- 不建立无上下文的“全局最佳模型”排名。
- 不让 shared router 读取宿主 tenant、trust、readiness、billing account 或 workflow state。
- 宿主可将自身硬约束投影为 provider-neutral routing context。
- router 不能绕过 `ReliableLlmDriver` 的 failure handling，也不能自行使用 credential。

### 7.6 Release Gate

- 每个 route decision 可解释、可序列化、可重放。
- Shadow 结果可以与当前静态路由进行同任务比较。
- 新策略必须证明位于质量—成本—延迟 Pareto 前沿，或明确服务于硬约束场景。
- 策略更新有版本、回滚和数据窗口边界。
- 任何证据不足场景均可退回 deterministic static selection。

## 8. v0.7：Model Composition

### 8.1 目标

在严格预算、安全和评测 gate 下，将多模型组合从实验能力升级为可选的共享执行计划。

### 8.2 首批执行模式

#### BestOfN

同一模型采用多个受控采样配置生成候选，由 scorer 或 judge 选择结果。适合可自动校验或候选差异有价值的任务。

#### PanelSynthesize

多个异构模型生成候选，由 synthesizer 归并、消歧或形成最终答案。适合研究、方案比较和复杂开放式任务。

#### Cascade

先调用成本较低的模型；当结果校验失败、置信不足或不满足结构要求时，再升级到能力更强的模型。该模式通常比无条件并行更容易获得成本收益。

### 8.3 暂缓模式

- 多轮模型辩论。
- 无上限自主增加候选模型。
- 将所有 provider 默认加入 panel。
- 候选模型并行执行具有外部副作用的工具调用。

### 8.4 Execution Plan

建议组合能力使用独立执行计划，而不是直接扩大 `LlmDriver` 的职责：

```text
Single
Fallback
Cascade
BestOfN
PanelSynthesize
```

每个 execution plan 至少声明：

- candidate routes。
- maximum calls。
- maximum estimated cost。
- deadline 和 per-attempt timeout。
- concurrency limit。
- partial failure policy。
- scorer/judge/synthesizer identity。
- cancellation behavior。
- tool-call policy。

### 8.5 工具与副作用安全

- 候选阶段默认只允许生成 tool-call proposal。
- 只有最终选中的结果可以进入宿主审批和工具执行流程。
- 共享 composition 层不得直接执行宿主工具。
- 候选中的工具调用必须保留来源 route、model 和 candidate id。
- 如果任务无法安全延迟副作用，必须退回 Single/Fallback/Cascade 模式。

### 8.6 Streaming 语义

- 候选结果尚未裁决前，不将候选文本作为正式 assistant stream 暴露。
- 可以提供 bounded progress event，例如 candidate started/completed 和 synthesis started。
- 如果调用方要求低延迟 token streaming，应优先使用 Single 或 Cascade early-commit 模式。
- early-commit 后不得静默切换到不同候选答案。

### 8.7 Release Gate

- 每种组合模式都有单模型基线和预先登记的评测指标。
- 组合必须在目标任务上证明质量、成本或延迟至少一项改进，且其他指标未突破调用方约束。
- budget、deadline、cancellation 和 partial failure 有确定性测试。
- tool proposal 不会在候选阶段产生外部副作用。
- 完整 attribution chain 可用于审计和问题复现。
- 所有组合模式默认 opt-in，并保留 Single/Fallback 回退路径。

## 9. v0.8：Federation And Governance

### 9.1 目标

在动态路由和模型组合产生真实运行证据后，建设跨进程和跨部署治理能力。

### 9.2 候选能力

- persisted provider/model health state。
- cross-process suppress 和 provider circuit breaker。
- signed/versioned catalog distribution、update 和 rollback。
- provider availability、price 和 model lifecycle governance。
- quota、budget 和 tenant policy adapter。
- remote credential vault、OAuth 和 auth gateway。
- execution attribution、audit 和 data locality enforcement。
- Ollama/local runtime discovery 与本地模型 inventory。

### 9.3 服务边界

以下能力不应默认进入轻量 Rust runtime：

- tenant/account/billing persistence。
- remote secret lifecycle。
- marketplace 商业流程。
- 长周期 telemetry aggregation。
- 全局策略发布和组织级审批。

这些能力更适合独立 governance service，并通过稳定 contract 与 `taiyi-llm` runtime 交互。

### 9.4 Release Gate

- owner boundary、persistence model、安全模型和 rollback path 已批准。
- health/circuit decision 可追溯到明确 evidence window。
- catalog 更新可验证签名、版本和来源，并可回滚。
- credential 和 account identity 不进入普通运行事件。
- 治理服务不可用时存在明确 fail-open 或 fail-closed 策略。

## 10. 共享层与宿主边界

### 10.1 应进入 `taiyi-llm`

- provider-neutral execution event contract。
- task-neutral evaluation primitives 和 scorer interface。
- route candidate、decision 和 replay contract。
- execution plan、budget、cancellation 和 composition lifecycle。
- provider/model identity、capability 和 price source contract。
- secret-safe error、diagnostic 和 attribution contract。

### 10.2 应留在宿主

- AgentOS `ModelRunner`、JSON decision、model run persistence。
- zen-agent `ChatModelPort`、ProviderProfile、trust/readiness、TUI 和 runtime event persistence。
- 用户、租户、角色、项目和 workflow 语义。
- 业务预算、审批规则、工具权限和外部副作用执行。
- UI、dashboard、运营报表和告警策略。

### 10.3 可能独立成服务

- 跨宿主 telemetry aggregation。
- live ranking evidence store。
- signed catalog registry。
- organization policy distribution。
- credential vault 和 provider auth gateway。
- marketplace、quota 和 billing control plane。

## 11. 数据、安全与隐私原则

- 默认事件只记录标识、计量、时序、稳定错误类型和决策摘要。
- prompt/response 内容采集必须由宿主显式授权，并使用独立数据分类和保留策略。
- 不以未经审计的模型 scorer 作为高风险任务的唯一质量依据。
- 组合候选和裁决结果必须保留来源与版本，避免无法归因的合成答案。
- route telemetry 必须限制标签基数，禁止把用户输入直接作为 tag。
- 训练、评测和线上运行数据必须区分，避免评测数据污染策略学习。
- live ranking 应设置最小样本量、时间衰减和冷启动规则。
- 策略不得因价格、供应商或区域变化静默改变；每次决策应记录策略版本。

## 12. 成本与计量模型演进

当前 `LlmUsage` 的 input/output/total token 适合作为基础，但后续版本需要以兼容方式支持：

- cached input read/write tokens。
- reasoning tokens。
- image、audio、file 和其他多模态计量单位。
- provider request fee 或非 token 计价单位。
- unknown、estimated 和 provider-reported usage 的来源区分。

成本估算必须继续保持 advisory，不等同于账单或额度扣减。精确 billing 和 account reconciliation 属于宿主或治理服务。

## 13. 版本前置收口

在启动 v0.5 实现前，应先完成以下维护事项：

- 统一 README、workspace crate version、Git tag 和发布文档中的版本表述。
- 统一 workspace repository URL、Git remote 和宿主依赖示例中的仓库身份。
- 将已完成版本的 Draft 文档更新为实际状态，或明确 Draft 与 release evidence 的关系。
- 明确 catalog fixture 的维护责任、价格更新频率和 source policy。
- 为 request sampling 增加未来组合所需的 provider-neutral 最小扩展设计，例如受控 seed/top-p，但不提前暴露无限 provider options。
- 为父子 execution、candidate 和 synthesis 定义稳定 trace identity。

## 14. 验证与发布策略

每个版本遵循以下证据顺序：

1. Contract tests。
2. Static fixtures and deterministic replay。
3. Offline evaluation。
4. Shadow validation。
5. Bounded adopter rollout。
6. Release closure and rollback rehearsal。

核心成功标准不是支持的 provider 数量，而是：

- 同等质量下降低成本或延迟。
- 同等预算下提高任务成功率。
- 决策可解释、可重放、可审计。
- 新策略可以按任务类型和宿主独立启停。
- 组合调用不突破成本、deadline、权限和副作用边界。
- 单模型和静态 fallback 路径始终可用作回退基线。

## 15. 风险与缓解

| 风险 | 缓解措施 |
| --- | --- |
| 模型错误高度相关，组合无收益 | 先做任务级评测；要求候选多样性证据；无收益任务退回单模型 |
| Judge 偏差或偏爱自身模型 | 多 scorer 比较；记录 judge 身份；加入确定性校验和人工抽检 |
| 并行调用导致成本放大 | plan 级最大调用数、预算、deadline 和并发限制 |
| streaming 候选泄漏或答案反转 | 裁决前只发送 progress；正式 token 只来自已提交结果 |
| 工具调用产生重复副作用 | 候选阶段只生成 proposal；最终候选进入宿主审批后才能执行 |
| live ranking 被短期异常污染 | 最小样本量、时间窗、置信度、冷启动和回滚策略 |
| shared router 吞噬宿主业务语义 | 只接收 provider-neutral context；用户、租户和 workflow 留在宿主 |
| telemetry 泄漏敏感数据 | bounded schema、默认不采集内容、secret scan 和高基数限制 |
| governance scope 过早膨胀 | v0.5-v0.7 先以 runtime contract 为主；重型控制面后置到独立服务 |

## 16. 建议的近期里程碑

### M0：Release And Identity Hygiene

- 修正文档、crate version、tag 和 repository identity 不一致。
- 确认 v0.4 实际发布基线和宿主 pin 状态。
- 冻结 v0.5 输入基线。

### M1：Execution Evidence Contract Audit

- 审计 complete、stream、retry、fallback 和 catalog cost 的现有事件缺口。
- 定义 logical execution、attempt、candidate 和 parent/child identity。
- 明确 shared event 与 host persistence 边界。

### M2：Observation Foundation

- 实现统一 execution event contract 和 sink。
- 覆盖 latency、TTFT、usage、cost 和 failure evidence。
- 完成 AgentOS 与 zen-agent bridge 消费验证。

### M3：Evaluation Harness

- 建立任务数据集、scorer interface 和 replay report。
- 建立当前静态 route 和单模型基线。
- 冻结 v0.6 routing acceptance metrics。

### M4：Composition Experiment

- 以非稳定实验模块实现 Cascade、BestOfN 和 PanelSynthesize。
- 严格限制模型数量、调用次数、预算和任务范围。
- 只输出实验报告，不直接承诺 v0.7 public API。

## 17. 一句话路线

> v0.5 建立证据，v0.6 学会选择模型，v0.7 学会组合模型，v0.8 再将模型网络治理为稳定、可信的智能协议。

## 18. 相关文档

- `docs/architecture/2026-05-31-taiyi-llm-future-version-roadmap.md`
- `docs/architecture/v0.4/2026-06-01-taiyi-llm-v0.4-design.md`
- `docs/architecture/v0.4/2026-06-02-taiyi-llm-v0.4-known-limitations.md`
- `docs/architecture/v0.4/2026-06-02-taiyi-llm-v0.5-governance-handoff.md`
- `docs/quality/test-coverage-matrix.md`
