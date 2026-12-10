# TASK-18 单机混部对照契约

当前进行 vLLM、原版 SGLang、xLLM 和 DeepInfer 的 910C 单机混部对照。按测得的关键路径，将 xLLM、DeepInfer 和胜出 vLLM 版本的有效机制整合至 SGLang。1P1D 保留为单机之后的复现阶段。单框架子目标继续按主验收机同档结果比较 xLLM 和 DeepInfer 是否各自超越 vLLM。

- 模型使用 Eco-Tech DeepSeek-V4.1-Flash-1017 W8A8，在同一台 910C 主机串行计分。八张物理 NPU、十六个逻辑设备，参考 attention TP4×DP4、EP16、BF16 KV 和 128-token 页。确认实际生效的 token 预算、逐 DP 活动请求数、Engram 放置、ACLGraph、FlashComm1 和 DSpark。跨框架选项须记录生效语义和路径。
- 固定原始输入 32K、64K、128K、256K，输出 1024 token，C16，每档 16 次预热和 32 次正式请求。采用同一 AISBench 版本和历史计时定义，保存首 token、token 间隔、有效请求数和墙时。主指标为总输出 TPS，统一报告平均和 P99 TTFT、TPOT。
- 更新后的融合目标按每档四个单框架的合格成绩计算。输出 TPS 至少为最高值的 1.5 倍，TTFT 和 TPOT 至多为对应最低值的三分之二。使用一致的统计口径，记录平均值及 P99。各框架的当前合格值用于计算阶段差距。
- vLLM 参考镜像采用官方 0.34.0rc1 A3，沿用 0.32.0rc1 最优正式启动配方、四个 DSpark 提案、同一权重和冻结输入。备用节点等量汇总吞吐增加 16.54%，主验收机增加 8.54%，主矩阵已纳入完整同机新版回执。原版 SGLang、xLLM 和 DeepInfer 镜像按现有固定版本执行。 [备用机四档](https://github.com/wio1997/Inference-Foundry/commit/2e7b745507376738850920a7693bea78202bbb9e) · [主验收机四档](https://github.com/wio1997/Inference-Foundry/commit/2351194395eabc598b818348c5881b1fc137537b)
- 固定输入的首个 128-token 块互异，重复同档前重新建立冷态。复核每阶段的输入 token、输出 token、有效请求数、并发及编译活动。当前正向验证保留短生成证据，正式结论绑定四档原始结果。
- 外部设备进程使受影响的测量失效，待整机空闲后按原租约流程复测。有外部 kill 或 stop 容器证据时，暂停该节点的新调度，改用已核对空闲且满足配方的节点。对前序异常退出的自动接续，先分类容器终止原因。已交还的两台节点继续排除。

## 主验收机正式回执

以下是 10-106 同机、同冻结请求口径的入选输出吞吐，按各档自己的合格回执取值。运行参数和原件摘要随矩阵归档。 [回执索引与五项矩阵](https://github.com/wio1997/Inference-Foundry/blob/f81be8121b390de2c12fa5d38bb92b741c10d5a2/reproduction/20261208/shared/main-host-formal-acceptance-selected-configs.json)

| 框架 | 冷 32K TPS | 冷 64K TPS | 冷 128K TPS | 冷 256K TPS |
| --- | ---: | ---: | ---: | ---: |
| 原版 SGLang | 397.8718 | 262.6034 | 156.2490 | 104.2411 |
| vLLM 0.34.0rc1 A3 | 375.2489 | 258.0879 | 143.3944 | 85.6498 |
| xLLM | 412.3473 | 235.0700 | 144.0319 | 109.4959 |
| DeepInfer | 267.0440 | 203.3623 | 118.0365 | 68.9613 |
| 融合 SGLang | 473.0595 | 379.6049 | 238.1093 | 150.9603 |

- vLLM 的官方 A3 ARM64 镜像清单为 `sha256:49bbf712010a34848db69bfbdf4153c60b007711db76eb313bbe6555a5ccb97c`。
- xLLM 的官方 A3 ARM64 镜像清单为 `sha256:44f3ca5ed6fddc5c970b4866179095dd646ab4fe875fe4935696ea3c6a7f2f22`，使用 CANN 9.3.0。运行引擎按 PR #3011 及项目覆盖绑定至各档回执。
- DeepInfer 使用源码 `61eaf4058d5aae1ba61eb725dded86b8117fdc8e`、CANN 9.2.1 和 A3 provider。各档入选回执记录实际配置。
- 融合 SGLang 的运行时镜像 ID 为 `sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517`，使用 TP4×DP4 attention 和 EP16。各档的 Decode 轮转、路由和原生尾层开关按对应的入选运行核对。

- SGLang 与 xLLM 的四设备 attention 组使用 TP，DeepInfer 的四设备组使用 CP。每个引擎的实际有效请求数、每组 token 预算、KV dtype 与页大小、图和草稿行为，以运行原件核对。
- 新版 xLLM 通过源码声明的参数配置调度与算子。旧 SWA bounded replay 开关的行为需要用新版长档证据核对。
- 四档显存预算和已生效优化选项随正式结果披露。主机上的排队或诊断阶段用时用于定位，计分使用正式请求回执。
- 当前主机的原版 SGLang 四档在原始预检和执行记录中曾使用备用机标签，矩阵保留了原回执文件名。主机归属以实际运行原件为准。 [原版 SGLang 四档复算](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/matched-four-framework-standby-preflight/spare-host-stock-four-tier-sqlite.json)

各引擎最新正式回执和未满足的验收条件见 [当前结果](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261208/shared/main-host-fusion-joint-targets.json)。

运行配置与验收证据见 [SGLang 当前融合入口](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/run_sglang_two_donor_smoke.sh) · [SGLang 实机数值对照](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/sglang-a3-two-donor-device-numeric-receipt.json) · [xLLM 四档入口](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/run_xllm_cann93_bench.sh) · [xLLM 镜像与编译回执](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/xllm-a3-official-image-tag-refresh-20261206.json) · [xLLM 完整引擎回执](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/xllm-a3-current-native-package.json) · [DeepInfer 恢复入口](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/queue_deepinfer_graph_headroom.sh) · [DeepInfer 固定源码](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/deepinfer-pr285-native-source-stage.json)。

## 当前主验收机的实测分母

主验收机四档单框架正式源已齐。64K、128K 由原版 SGLang 给出分母，32K、256K 由 xLLM 给出。xLLM 当前在 32K、128K 和 256K 吞吐领先同机 vLLM 0.34.0rc1，DeepInfer 各档仍低于新版。后续同口径单框架若取得更高的合格成绩，相应档位的目标随之更新。 [当前可复算矩阵](https://github.com/wio1997/Inference-Foundry/commit/f81be8121b390de2c12fa5d38bb92b741c10d5a2)

| 输入 | 最快单框架 | 已测 TPS | 融合 SGLang TPS | 1.5× 目标 TPS | 尚需节省的墙时 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | xLLM | 412.35 | 473.06 | 618.52 | 16.29 秒 |
| 64K | 原版 SGLang | 262.60 | 379.60 | 393.91 | 3.13 秒 |
| 128K | 原版 SGLang | 156.25 | **238.11** | 234.37 | 已达标，富余 2.19 秒 |
| 256K | xLLM | 109.50 | 150.96 | 164.24 | 17.56 秒 |

同一组正式回执的延迟见下表。目标为每档各自最佳单框架延迟的三分之二，绝对值按秒或毫秒计。

| 输入 | TTFT 均值 实测／目标（秒） | TTFT P99 实测／目标（秒） | TPOT 均值 实测／目标（毫秒） | TPOT P99 实测／目标（毫秒） |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 5.05／3.45 | 10.71／7.97 | 25.6／18.2 | 42.4／30.87 |
| 64K | 10.61／9.49 | **21.50／21.75** | 29.0／27.6 | **54.2／55.73** |
| 128K | 19.05／16.39 | 40.37／36.56 | 40.9／40.53 | 79.2／78.73 |
| 256K | 38.68／32.32 | 80.41／69.72 | 62.6／57.27 | **99.2／104.2** |

当前 20 项联合目标通过 4 项。冷 64K 的 P99 TTFT 和 P99 TPOT、冷 128K 的 TPS、冷 256K 的 P99 TPOT 已通过。各档五项指标取自各自同一轮合格回执。

## 上一主对照主机的可计算下限

以下仅使用取得 xLLM 113.6161 TPS 的主对照主机已经核对的单框架数据。后续更高的合格成绩将抬高当档目标。

| 输入 | 主机已核对最高单框架 TPS | 来源 | 融合 TPS 暂时下限 |
| ---: | ---: | --- | ---: |
| 32K | 369.9151 | vLLM | 554.8727 |
| 64K | 228.2601 | SGLang 原版 | 342.3902 |
| 128K | 178.5841 | SGLang 原版 | 267.8762 |
| 256K | 113.6161 | xLLM | 170.4241 |

冷 256K 的 32×1024 输出对应最多 192.27 秒。同机融合版已达到 155.7650 TPS、210.37 秒，暂时需要再缩短 18.09 秒。原版 91.9133 TPS，融合版是当前同机最高已知单框架成绩的 1.371 倍。 [四提案 vLLM](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/vllm-same-host-reference/xllm-host-vllm-four-proposal-4tier-qualified.json) · [同机融合 256K](https://github.com/wio1997/Inference-Foundry/blob/0f33d0767583562d31566d0f6e845d9e780a8fb2/reproduction/20261205/xllm-a3/sglang-a3-bounded-replay/cold256-bounded-replay-samehost-qualified.json) · [xLLM 256K](https://github.com/wio1997/Inference-Foundry/blob/b0f1f1b34307ea7304d8c102f1fa26fa2766b976/reproduction/20261205/xllm-a3/xllm-pr3011-native/cold256-decode-off-retry-qualified.json)

## 初始参考值

根据 2026-11-28 Foundry 归档复算，以下以历史 SGLang 吞吐乘以 1.5，单位为 token/s。

| 输入 | 历史 SGLang | 历史 vLLM | 历史 SGLang ×1.5 |
| --- | ---: | ---: | ---: |
| 32K | 414.1474 | 367.3681 | 621.22 |
| 64K | 260.8973 | 237.7842 | 391.35 |
| 128K | 175.2514 | 144.3875 | 262.88 |
| 256K | 99.6178 | 75.4296 | 149.43 |

历史对照入口见 [单机 Foundry 归档](https://github.com/wio1997/Inference-Foundry/tree/sglang-dsv4.1flash1017-910c) · [双机 1P1D Foundry 归档](https://github.com/wio1997/Inference-Foundry/tree/sglang-dsv4.1flash1017-910c-pd)。
