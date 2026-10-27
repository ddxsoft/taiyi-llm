# v0.4.4 宿主桥接迁移补丁

这两份补丁是候选 path 模式中已验证的最小源码迁移，尚未应用到原宿主。它们不修改宿主依赖声明或 lockfile，也不启用默认总时限。正式 v0.4.4 tag 可取得后，须将五个 Git 依赖与 lockfile 一并升级，再应用对应补丁并重跑宿主准入。

| 补丁 | 原宿主基线 | 内容 |
| --- | --- | --- |
| [agentos-bridge.patch](agentos-bridge.patch) | tyagent-os f9978524451617da6a3a78e1275d817c88910db7 | metadata 补 None；总时限错误映射 NonRetryable；新增投影测试 |
| [zen-agent-bridge.patch](zen-agent-bridge.patch) | zen-agent f2d88fa1c93c0665109e12aaba0e7be70435e1e4 | project/factory 样例补 None；总时限错误映射 timeout；新增投影测试 |

AgentOS 的 Git 根目录是 `E:/taiyi-soft/tyagent-os`，workspace 位于其 `agentos/` 子目录。因此该补丁的路径带 `agentos/` 前缀；zen-agent 补丁使用其仓库根路径。

以下只读检查已逐文件通过，没有跳过文件：

```powershell
git -C E:/taiyi-soft/tyagent-os apply --check --verbose E:/taiyi-soft/taiyi-llm/docs/operations/v0.4.4-host-migration/agentos-bridge.patch
git -C E:/taiyi-soft/zen-agent apply --check --verbose E:/taiyi-soft/taiyi-llm/docs/operations/v0.4.4-host-migration/zen-agent-bridge.patch
```

实际应用前重新检查宿主基线与差异；补丁冲突时重新核对对应字段和错误投影，不移除原测试断言。完整命令、候选依赖验证和输入指纹见 [v0.4.4 发布验证](../v0.4.4-release-validation.md)。
