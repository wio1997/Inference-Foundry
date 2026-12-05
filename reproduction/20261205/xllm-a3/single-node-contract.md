# TASK-18 单机混部对照契约

当前项目先完成 SGLang、xLLM 和 DeepInfer 的单机混部对照，随后按测得的关键路径选择可融合的调度和执行机制。vLLM 0.32.0rc1 是 Foundry 历史复跑对象，1P1D 在单机阶段之后接续。

- 模型使用 Eco-Tech DeepSeek-V4.1-Flash-1017 W8A8，在同一台 910C 主机串行计分。八张物理 NPU、十六个逻辑设备，参考 attention TP4×DP4、EP16、BF16 KV 和 128-token 页。确认实际生效的 token 预算、逐 DP 活动请求数、Engram 放置、ACLGraph、FlashComm1 和 DSpark。跨框架选项须记录生效语义和路径。
- 固定原始输入 32K、64K、128K、256K，输出 1024 token，C16，每档 16 次预热和 32 次正式请求。采用同一 AISBench 版本和历史计时定义，保存首 token、token 间隔、有效请求数和墙时。主指标为总输出 TPS，统一报告平均和 P99 TTFT、TPOT。
- 融合目标以每档同口径三框架的最佳输出 TPS 为分母，重构版 SGLang 目标为其 1.5 倍。先用历史 SGLang 数据计算参考值，三框架本轮数据齐全后冻结分母。数值与生成功能先核对，延迟和失败率随吞吐同时披露。
- 固定输入的首个 128-token 块互异，重复同档前重新建立冷态。复核每阶段的输入 token、输出 token、有效请求数、并发及编译活动。当前正向验证保留短生成证据，正式结论绑定四档原始结果。

## 当前正式候选

| 框架 | 已核对的运行入口与参数 | 当前验证边界 |
| --- | --- | --- |
| SGLang | 运行时镜像 ID 为 `sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517`。沿用 Foundry 的 TP4×DP4 attention、EP16 及数据配方，融合版增加 Engram 查表重叠与 FuseEP 路由缓冲区复用。 | 原版四档已实测并核对。融合版数值对照及短生成已通过，四档正式成绩待取得。 |
| xLLM | 最新官方 A3 ARM64 镜像清单为 `sha256:44f3ca5ed6fddc5c970b4866179095dd646ab4fe875fe4935696ea3c6a7f2f22`，源码 `2437a395e2840fe7bed127babf34f5817d3fe5d6`，CANN 9.3.0。16 rank、DP4、EP16、CP1，单序列 Prefill chunk 为 8192，全局 token 预算为 32768，四个 DSpark 提案。1017 补丁通过私有共享内存路径配置 Engram。 | 新版原生整包通过，主节点已核验接收；固定镜像的链接与 CLI 检查已通过。四档按 32K、64K、128K、256K 启动，整机和短生成仍待验证。PR #2844 与 CANN 9.1 的原结果作为先前版本证据保留，256K 曾在解码侧回放时显存不足。 |
| DeepInfer | 当前入口为 PR #285 源码 `61eaf4058d5aae1ba61eb725dded86b8117fdc8e`、CANN 9.2.1 基础镜像及 A3 provider。EP16、CP4 派生 DP4，各组容量配置为 4 条序列、8192 batched tokens，最大长度 270336，NextN 为 4。正式恢复臂的显存利用率为 0.964。 | PR #267 的预热超时保留为历史证据。PR #285 已通过短生成相关验证，0.964 版本的捕图、长输入和正式四档仍待运行。 |

- SGLang 与 xLLM 的四设备 attention 组使用 TP，DeepInfer 的四设备组使用 CP。每个引擎的实际有效请求数、每组 token 预算、KV dtype 与页大小、图和草稿行为，以运行原件核对。
- 新版 xLLM 通过源码声明的参数配置调度与算子。旧 SWA bounded replay 开关的行为需要用新版长档证据核对。
- 四档显存预算和已生效优化选项随正式结果披露。主机上的排队或诊断阶段用时用于定位，计分使用正式请求回执。

运行配置与验收证据见 [SGLang 当前融合入口](run_sglang_two_donor_smoke.sh) · [SGLang 实机数值对照](sglang-a3-two-donor-device-numeric-receipt.json) · [xLLM 四档入口](run_xllm_cann93_bench.sh) · [xLLM 镜像与编译回执](xllm-a3-official-image-tag-refresh-20261206.json) · [xLLM 完整引擎回执](xllm-a3-current-native-package.json) · [DeepInfer 恢复入口](queue_deepinfer_graph_headroom.sh) · [DeepInfer 固定源码](deepinfer-pr285-native-source-stage.json)。

## 初始参考值

根据 2026-11-28 Foundry 归档复算，以下以历史 SGLang 吞吐乘以 1.5，单位为 token/s。

| 输入 | 历史 SGLang | 历史 vLLM | 历史 SGLang ×1.5 |
| --- | ---: | ---: | ---: |
| 32K | 414.1474 | 367.3681 | 621.22 |
| 64K | 260.8973 | 237.7842 | 391.35 |
| 128K | 175.2514 | 144.3875 | 262.88 |
| 256K | 99.6178 | 75.4296 | 149.43 |

历史对照入口见 [单机 Foundry 归档](https://github.com/wio1997/Inference-Foundry/tree/sglang-dsv4.1flash1017-910c) · [双机 1P1D Foundry 归档](https://github.com/wio1997/Inference-Foundry/tree/sglang-dsv4.1flash1017-910c-pd)。
