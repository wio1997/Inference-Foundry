# DeepInfer · DeepSeek-V4.1-Flash-1017 W8A8 · 昇腾 910C

这里归档 TASK-18 的 DeepInfer 单框架适配与调优。现有 cold C16 测量仍有差距，冷 128K 紧邻同机四提案对照是 65.71 对 151.98 输出 token/s。历史分支曾在约 90% KV 命中、C8 下领先 vLLM，相关原件也已建立索引。

主验收机冷 256K 的当前合格方案为 68.96 TPS，同机 vLLM 为 80.06 TPS。最长流超过 1 秒的间隔中，有 308.76 秒与其他请求等待首词重叠。备用机已接续 12K 分块验证。 [原始时间线复算](reproduction/20261208/deepinfer-a3/deepinfer-critical-path/primary-cold256-slot-vote-on-critical-stream.json) · [验证入口](reproduction/20261208/deepinfer-a3/deepinfer-critical-path/spare-cold256-prefill12288-preflight.json)

| 入口 | 内容 |
| --- | --- |
| [复现环境与启动步骤](docs/task-18-deepinfer/REPRODUCTION.md) | PR #285、A3 镜像、CPU 权重布局、原生算子、配卡和冻结负载 |
| [正式测试报告](docs/task-18-deepinfer/RESULTS.md) | 冷负载差距、几何改动、局部候选和历史对照的适用边界 |
| [Packed Prefill 调优与整模回执](reproduction/20261208/deepinfer-a3/deepinfer-packed-service/) | 归一化、页索引、请求级证据、64K 与 128K 的不同结论 |
| [Engram NUMA](reproduction/20261208/deepinfer-a3/deepinfer-engram-numa/) | 真实 CANN 注册、两张共享表、两 rank 查表、整模冷 64K 正式窗口 |
| [W8A8 路由与混合行数](reproduction/20261208/deepinfer-a3/deepinfer-w8-mega-moe/) | 真机 EP4、EP16、统一物理行数、原生 MegaMoE 同图对照 |
| [历史 DeepInfer 部署与冻结果](https://github.com/wio1997/Inference-Foundry/tree/ea3b18d3222259902d9c31957e635724f5ef5d3e/projects/deepinfer-dsv41-910c) | 旧版 DP2×TP8、EP16、热前缀两轮及同机 vLLM 对照 |
