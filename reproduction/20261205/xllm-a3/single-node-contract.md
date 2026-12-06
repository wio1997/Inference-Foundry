# TASK-18 单机混部对照契约

当前先完成 vLLM 0.32.0rc1、原版 SGLang、新版 xLLM 和 DeepInfer 的 910C 单机混部对照。xLLM 和 DeepInfer 各档输出 TPS 均须超过同口径的 vLLM。按测得的关键路径，将 xLLM、DeepInfer 和 vLLM 的有效机制整合至 SGLang。1P1D 保留为单机之后的复现阶段。

- 模型使用 Eco-Tech DeepSeek-V4.1-Flash-1017 W8A8，在同一台 910C 主机串行计分。八张物理 NPU、十六个逻辑设备，参考 attention TP4×DP4、EP16、BF16 KV 和 128-token 页。确认实际生效的 token 预算、逐 DP 活动请求数、Engram 放置、ACLGraph、FlashComm1 和 DSpark。跨框架选项须记录生效语义和路径。
- 固定原始输入 32K、64K、128K、256K，输出 1024 token，C16，每档 16 次预热和 32 次正式请求。采用同一 AISBench 版本和历史计时定义，保存首 token、token 间隔、有效请求数和墙时。主指标为总输出 TPS，统一报告平均和 P99 TTFT、TPOT。
- 融合目标以每档同口径四个单框架的最佳输出 TPS 为分母，重构版 SGLang 目标为其 1.5 倍。xLLM、DeepInfer、vLLM 与原版 SGLang 的合格数据齐全后冻结分母，现有合格成绩只用于计算最低起点。数值与生成功能先核对，延迟和失败率随吞吐同时披露。
- 固定输入的首个 128-token 块互异，重复同档前重新建立冷态。复核每阶段的输入 token、输出 token、有效请求数、并发及编译活动。当前正向验证保留短生成证据，正式结论绑定四档原始结果。

## 当前正式候选

| 框架 | 已核对的运行入口与参数 | 当前验证边界 |
| --- | --- | --- |
| vLLM 0.32.0rc1 | 固定 A3 镜像，沿用 Foundry 单机 TP4×DP4、EP16 和四提案配方。 | 当前同机冷前缀四档均已实测，核对 192 条预热和正式请求的客户端时钟。 |
| SGLang | 运行时镜像 ID 为 `sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517`。沿用 Foundry 的 TP4×DP4 attention、EP16 及数据配方，融合版增加 Engram 查表重叠与 FuseEP 路由缓冲区复用。 | 原版和双供体候选四档均已复核。256K 四组均已计分，实测最高是仅 Engram 的 111.4364 token/s。mixed chunk 完成 32 条正式请求，下降到 71.4233 token/s，保留仅 Engram。接续 Prefill 延迟对照。 |
| xLLM | 官方 A3 ARM64 镜像清单为 `sha256:44f3ca5ed6fddc5c970b4866179095dd646ab4fe875fe4935696ea3c6a7f2f22`，源码 `2437a395e2840fe7bed127babf34f5817d3fe5d6`，CANN 9.3.0。16 rank、DP4、EP16、CP1，单序列 Prefill chunk 8192、全局 token 预算 32768、四个 DSpark 提案。 | 零提案完成实际 16-token 短生成。四提案 eager 与 16-rank ACL 均完成实际短生成。32K 预热因 W8A8 MoE 临时分配峰值退出，8192 行分块候选已起容器。旧 PR #2844 与 CANN 9.1 有三档诊断成绩，当前镜像的正式四档待验。 |
| DeepInfer | 当前入口为 PR #285 源码 `61eaf4058d5aae1ba61eb725dded86b8117fdc8e`、CANN 9.2.1 与 A3 provider。EP16、CP4 派生 DP4，每组 4 序列、8192 batched tokens，最大长度 270336，NextN 为 4，显存利用率 0.964。 | 四档均有稳态回执，输出吞吐 68.1311 / 43.5119 / 30.2345 / 17.8201 token/s，均低于同机 vLLM。已排队以 Decode 图分项定位前向损失。 |

- SGLang 与 xLLM 的四设备 attention 组使用 TP，DeepInfer 的四设备组使用 CP。每个引擎的实际有效请求数、每组 token 预算、KV dtype 与页大小、图和草稿行为，以运行原件核对。
- 新版 xLLM 通过源码声明的参数配置调度与算子。旧 SWA bounded replay 开关的行为需要用新版长档证据核对。
- 四档显存预算和已生效优化选项随正式结果披露。主机上的排队或诊断阶段用时用于定位，计分使用正式请求回执。

运行配置与验收证据见 [SGLang 当前融合入口](run_sglang_two_donor_smoke.sh) · [SGLang 实机数值对照](sglang-a3-two-donor-device-numeric-receipt.json) · [xLLM 四档入口](run_xllm_cann93_bench.sh) · [xLLM 镜像与编译回执](xllm-a3-official-image-tag-refresh-20261206.json) · [xLLM 完整引擎回执](xllm-a3-current-native-package.json) · [DeepInfer 恢复入口](queue_deepinfer_graph_headroom.sh) · [DeepInfer 固定源码](deepinfer-pr285-native-source-stage.json)。

## 当前可计算的融合下限

xLLM 四档仍未取得有效分数。以下以原版 SGLang、vLLM 和 DeepInfer 当档最高合格吞吐计算临时下限。xLLM 若超过已测最高值，该档验收线还会提高。

| 输入 | 目前最高单框架 TPS | 融合 TPS 下限 | 已测候选 TPS | 候选至少还需提升 |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 369.07 | 553.61 | 360.60 | 53.52% |
| 64K | 257.36 | 386.04 | 274.77 | 40.49% |
| 128K | 164.61 | 246.92 | 177.63 | 39.01% |
| 256K | 101.50 | 152.24 | 111.44 | 36.62% |

256K 以仅 Engram 候选为起点，正式批次至少需要节省 78.82 秒。当前同时存在等待首 token 和流式输出的 244.47 秒已超过整个批次的目标时间。客户端区间用于选择调度对照，设备耗时仍需由设备证据归因。[下限与时钟预算](fusion-current-lower-bound.json)

## 初始参考值

根据 2026-11-28 Foundry 归档复算，以下以历史 SGLang 吞吐乘以 1.5，单位为 token/s。

| 输入 | 历史 SGLang | 历史 vLLM | 历史 SGLang ×1.5 |
| --- | ---: | ---: | ---: |
| 32K | 414.1474 | 367.3681 | 621.22 |
| 64K | 260.8973 | 237.7842 | 391.35 |
| 128K | 175.2514 | 144.3875 | 262.88 |
| 256K | 99.6178 | 75.4296 | 149.43 |

历史对照入口见 [单机 Foundry 归档](https://github.com/wio1997/Inference-Foundry/tree/sglang-dsv4.1flash1017-910c) · [双机 1P1D Foundry 归档](https://github.com/wio1997/Inference-Foundry/tree/sglang-dsv4.1flash1017-910c-pd)。
