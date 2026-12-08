# DeepInfer PR #285 · 910C 单机冷负载测试报告

历史热前缀领先有原件。当前冷 C16 的 DeepInfer 仍落后同机 vLLM。新的 128K 对照原组为 65.71 对 151.98 输出 token/s，吞吐差 56.76%。

表 0-2 文档基本信息

| 字段 | 填写内容 |
| --- | --- |
| 文档名称与编号 | TASK-18-DI-06 DeepInfer 冷负载与历史对照 |
| 版本与状态 | V1.0，2026-12-08，证据自查 |
| 项目、作者与审核 | 推理框架调优，Codex 执行及原件复核 |
| 适用对象 | DeepInfer PR #285，DeepSeek-V4.1-Flash-1017 W8A8，昇腾 910C 单机 |
| 读者与准备知识 | 推理服务、设备租约和 AISBench 执行人员 |
| 目的与交付结果 | 保留实际调优、端到端差距与局部结果边界 |
| 关联资料 | [复现与启动](REPRODUCTION.md)，Foundry TASK-18 |
| 数据与访问范围 | 公开代码和脱敏回执，设备原件按项目授权归档 |

表 0-3 修订记录

| 版本与日期 | 修改章节 | 变更原因及具体内容 | 编写/复核 |
| --- | --- | --- | --- |
| V1.0 · 2026-12-08 | 全文 | 迁入 DeepInfer 独立分支，保留历史与当前边界 | Codex 自查 |

## 1 概述

表 06-1 报告信息

| 字段 | 填写内容 |
| --- | --- |
| 编号、版本与日期 | TASK-18-DI-06 V1.0，2026-12-08 UTC+08 |
| 对象与依据 | PR #285，冻结 AISBench 四档冷负载，主度量为端到端输出 TPS |
| 环境及执行人员 | 16 逻辑设备，DP4、EP16、CP4，Codex 执行及原件复核 |
| 结论摘要 | 64K 几何候选值得保留，128K 同一改动回退。最新同机参考仍领先 |

## 2 执行环境与偏差

表 06-2 执行偏差

| 计划要求 | 实际情况 | 影响及处理 | 关联运行/记录 |
| --- | --- | --- | --- |
| 冷 C16 同机正式 | 历史领先条件约 90% KV 命中、C8、DP2×TP8 | 独立保存以追查优化历史，当前冷批次按 C16 裁定 | [历史绑定](../../reproduction/20261208/deepinfer-a3/deepinfer-historical-win-current-cold-gap.json) |
| 同样四个提案 | 某些旧参考使用五个提案 | 旧值仅作历史，新的四提案同机结果用于对应场景 | [128K 同机参考](../../reproduction/20261208/deepinfer-a3/vllm-same-host-reference/spec4-geometry-host-128k-qualified.json) |

## 3 执行结果

表 06-3 用例结果

| 用例及运行编号 | 预期判据 | 实际结果 | 状态 | 证据/缺陷 |
| --- | --- | --- | --- | --- |
| Packed 冷 32K、64K | 32 条完整输出且正式零编译 | 171.8183 / 102.1355 token/s | 已测，低于旧参考 | [32K](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-32k-steady-qualified.json) · [64K](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-64k-steady-qualified.json) |
| Packed 冷 128K、256K | 32 条完整输出且正式零编译 | 早期 54.9294 / 32.6006 token/s | 已测，低于旧参考 | [128K](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-128k-steady-qualified.json) · [256K](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-256k-steady-qualified.json) |
| 几何 128 同机冷 64K | 收益与数值、质量分别核查 | 102.5816→115.4843 token/s，固定答案两组各 16/16 | 保留候选 | [正式](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-prefill-geometry/packed-geometry-64k-pair-qualified.json) · [质量](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-prefill-geometry/packed-geometry-64k-quality-qualified.json) |
| 几何 128 同机冷 128K | 原组、候选和参考配对 | 65.7144→62.1425 token/s；vLLM 151.9800 | 回退 | [配对](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-prefill-geometry/packed-geometry-128k-pair-qualified.json) |

四档 Packed 均有实测。所有档位均超越同机 vLLM 的整体验收尚未达成。

## 4 性能与质量分析

表 06-4 对比结果

| 指标/单位/统计值 | 基线 | 本次 | 变化 | 判定及数据位置 |
| --- | --- | --- | --- | --- |
| 64K 几何布局输出 token/s | 102.5816 | 115.4843 | +12.58% | 同机配对单次结果 |
| 128K 几何布局输出 token/s | 65.7144 | 62.1425 | −5.44% | 对 128K 保留原配置 |
| 128K 同机 vLLM 对 DeepInfer 原组 | 151.9800 | 65.7144 | −56.76% | [四提案同期同机范围](../../reproduction/20261208/deepinfer-a3/vllm-same-host-reference/spec4-geometry-host-128k-qualified.json) |
| W8A8 EP16 20 行设备图耗时，ms | 0.70283 | 0.67282 | −4.27% | 仅设备探针，固定权重和路由 |
| W8A8 EP16 混合行数设备图耗时，ms | 0.70946 | 0.69026 | −2.71% | 真实设备探针，各 rank 计数和结果逐值一致 |

相对变化采用`（本次÷基线−1）×100%`。64K Engram 的独立正式窗口为 116.4834 对 115.4843 token/s，P99 TTFT 增长，预热仍有编译，保留对照配置。历史同机两轮 608.90/605.91 对 462.53/525.21 token/s，属于旧热负载。[Engram 正式窗口](../../reproduction/20261208/deepinfer-a3/deepinfer-engram-numa/cold64-model-formal-observed.json) · [历史原件](https://github.com/wio1997/Inference-Foundry/tree/ea3b18d3222259902d9c31957e635724f5ef5d3e/projects/deepinfer-dsv41-910c)

冷 128K 的单 driver 诊断完整退出。8192 行 Prefill 的 rank 0 设备任务跨度为 2388.71 ms。`SparseFlashMlaMetadata` 发生 1216 次，去重时间并集 225.66 ms。同切片 `SparseFlashMla` 也发生 1216 次，并集 155.76 ms。20 行 Decode 的设备任务跨度为 74.18 ms，其中 `SparseFlashMlaPacked` 发生 43 次，并集 9.28 ms。各类别间时间可能重叠，采样只覆盖各一步及单 driver。实际 Prefill 源码每个分块依据有效键数生成元数据，后续候选需要保留该依赖。[采集回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/phase-capture-complete.json) · [设备归因](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/phase-attribution.json)

通过同设备、stream、task ID 和两端时间匹配，Prefill 的 1504 条未命名 MIX_AIC 任务中识别出 1502 条，主要是 SparseFlashMla、GroupedMatmul 和 QLI。设备任务和逻辑调用的计数口径不同。候选复用单页调度元数据，计算入口继续传实际有效长度。同卡两组混合长度输入的 BF16 输出和 LSE 完全相同，515 行 10.739→9.473 ms，2048 行 44.430→38.889 ms。冷 128K 整模已排队，准备复用同机原组和四提案 vLLM 回执。[任务绑定](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/phase-native-bindings.json) · [单卡对照](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/conservative-packed-schedule-device.json)

冷 128K 候选的正式窗口完成 32 条满长请求，零编译。独立复算 **73.1791 token/s**，相对同机原组 65.7144 token/s 高 11.36%，同机 vLLM 为 151.9800 token/s。预热仍改变 113 个编译产物，整轮退出 1。本批仅保留正式窗口观测，已启动复用同节点 Triton 编译文件的新进程，正式计时结束后复验固定答案。[正式窗口及偏差](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/cold128-packed-schedule-formal-observed.json)

复用同机编译文件后，128K 预热和正式均零编译，32 条请求满长。设备调度候选为 **67.7055 token/s**，相较原组 **65.7144** 高 **3.03%**，首字均值和 P99 分别为 77.53 秒和 158.30 秒。计时后客户端缺失，质量验证已迁到另一授权节点。两次吞吐增幅存在差异，当前零编译复测结果采用 3.03% 这一观测值。[零编译复测及迁移回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/cold128-packed-schedule-seeded-formal.json)

同一候选和权重在迁移节点完成 128K 固定答案，16/16 逐字正确，短正控 2/2。该节点的四提案 vLLM 参考已接续启动，后续同机性能仍待测。[迁移质量回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/cold128-packed-schedule-relocated-quality.json)

## 5 缺陷及未完成事项

表 06-5 缺陷与复测

| 问题/用例 | 首次表现与影响 | 修改内容及版本 | 复测结果/运行 | 后续要求 |
| --- | --- | --- | --- | --- |
| 整模首 token 后耗时 | 冷 128K 在首 token 后窗口偏长 | 评估请求节拍和实际设备关键路径 | 固定首 token 后时长的条件上限为 101.16 token/s | 继续校验实际长上下文 Decode、通信与调度 |
| EP16 W8 融合 | 合成 EP16 仅有局部收益 | 统一物理行数，保留空 rank 通信 | 数值逐值，混合 DP 吞吐尚未测整模 | 独立验执行路径和端到端收益 |

## 6 结论与材料索引

当前冻结环境下，几何候选在冷 64K 形成可追溯阶段证据，冷 128K 不延用。热前缀历史领先与四档冷态验收分开记录。部署、回退和耗时证据入口见[复现文档](REPRODUCTION.md)及[W8A8 EP16 混合行数回执](../../reproduction/20261208/deepinfer-a3/deepinfer-w8-mega-moe/route-probe-ep16-mixed-qualified.json)。
