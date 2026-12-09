# TASK-18 DeepSeek-V4.1-Flash-1017 单机混部阶段测试报告

主验收机四档性能数据已齐。xLLM 在 64K、128K 和 256K 的输出吞吐超过同机 vLLM，DeepInfer 四档均低于同机 vLLM。融合 SGLang 四档均高于最佳单框架，倍率为 1.129～1.379，尚未达到逐档 1.5 倍。

表 0-2 文档基本信息

| 字段 | 填写内容 |
| --- | --- |
| 文档名称与编号 | TASK-18 单机混部阶段测试报告，TASK-18-TSR-01 |
| 版本与状态 | V0.1，2026-12-09，阶段性测量汇总 |
| 项目、作者与审核 | 推理框架重构 TASK-18，Codex 执行及整理，文档自查 |
| 适用对象 | 昇腾 910C 单机、DeepSeek-V4.1-Flash-1017 W8A8、同机冷输入 |
| 读者与准备知识 | 进行达标评审和继续调优的工程师，需具备 Foundry 任务分支读取权限 |
| 目的与交付结果 | 核对四档同机吞吐和时延、定位未达标档位及对应原件 |
| 关联资料 | [主机选定正式矩阵](main-host-formal-acceptance-selected-configs.json)及[复算入口](summarize_main_host_acceptance.py)，本报告采用 [2026-12-09 阶段数据快照](https://github.com/wio1997/Inference-Foundry/blob/eea8637f883202c9caa1b416cad73011146ef400/reproduction/20261208/shared/main-host-formal-acceptance-selected-configs.json) |
| 数据与访问范围 | 项目内可见，正文使用主机角色名称，输入与启动记录保留在相应任务分支的受控原件中 |

表 0-3 修订记录

| 版本与日期 | 修改章节 | 变更原因及具体内容 | 编写/复核 |
| --- | --- | --- | --- |
| V0.1／2026-12-09 | 1～6 | 从当前选定矩阵汇总达标判据及四档数据，标注质量记录边界 | Codex 编写并自查 |

## 1 概述

表 06-1 报告信息

| 字段 | 填写内容 |
| --- | --- |
| 编号、版本与日期 | TASK-18-TSR-01，V0.1，2026-12-09，Asia/Shanghai。各批起止见原始回执 |
| 对象与依据 | 同一主验收机上五种配置的四档输出吞吐、首字延迟和平均每输出 token 耗时。目标按 TASK-18 冻结合同执行 |
| 环境及执行人员 | 单机混部，八张物理 910C、十六个逻辑设备。执行和独立 SQLite 复算均按主机编号归档 |
| 结论摘要 | 12 个阶段判据通过 3 个，未达标 9 个。阶段性结果支持继续调优，整体验收待完成 |

## 2 执行环境与偏差

表 06-2 执行偏差

| 计划要求 | 实际情况 | 影响及处理 | 关联运行/记录 |
| --- | --- | --- | --- |
| 同机相同模型和冷态 | Eco-Tech DeepSeek-V4.1-Flash-1017 W8A8，固定 32K／64K／128K／256K 输入和 1,024 输出 | C16，每档 16 条预热、32 条正式。选定得分窗口无新增编译 | [选定正式矩阵](main-host-formal-acceptance-selected-configs.json) |
| 对齐有效并行及提案口径 | SGLang、xLLM 与 vLLM 按四个 DP 的 16 逻辑设备组执行，DeepInfer 实际使用 EP16、CP4。四提案对照 | 各框架的启动参数和有效配置随原回执保存。并行实现、运行时和配置按引擎记录 | [阶段矩阵及回执摘要](main-host-formal-acceptance-selected-configs.json) |
| 冻结软件来源 | vLLM Ascend 0.32.0rc1 A3、xLLM 的 A3 开发底座与 #3011 构建、DeepInfer #285 的 A3 适配，以及原版和融合 SGLang。逐档所选覆盖见各自回执 | 具体启动文件、镜像及加载版本由各运行回执定位。本报告未汇总驱动和固件字段 | [当前代码及版本归档](../../../README.md) |

## 3 执行结果

表 06-3 用例结果

| 用例及运行编号 | 预期判据 | 实际结果 | 状态 | 证据/缺陷 |
| --- | --- | --- | --- | --- |
| M-03／32K DeepInfer | TPS > 367.75 | 267.04 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-04／32K xLLM | TPS > 367.75 | 360.59 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-05／32K 融合 SGLang | TPS ≥ 596.81 | 449.00 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-03／64K DeepInfer | TPS > 222.26 | 195.44 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-04／64K xLLM | TPS > 222.26 | 235.07 TPS | 通过 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-05／64K 融合 SGLang | TPS ≥ 393.91 | 350.76 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-03／128K DeepInfer | TPS > 131.05 | 118.04 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-04／128K xLLM | TPS > 131.05 | 144.03 TPS | 通过 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-05／128K 融合 SGLang | TPS ≥ 234.37 | 214.55 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-03／256K DeepInfer | TPS > 80.06 | 68.96 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-04／256K xLLM | TPS > 80.06 | 109.50 TPS | 通过 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |
| M-05／256K 融合 SGLang | TPS ≥ 164.24 | 150.96 TPS | 未达标 | [主机矩阵](main-host-formal-acceptance-selected-configs.json) |

本阶段共 12 个适用吞吐判据，均已取得正式结果。3 个通过，9 个未达标。四档各五种配置共 20 行选定测量。多次试验、被剔除的窗口和备用机对照独立保留。

## 4 性能与质量分析

表 06-4 对比结果

| 指标/单位/统计值 | 基线 | 本次 | 变化 | 判定及数据位置 |
| --- | --- | --- | --- | --- |
| 融合吞吐／32K／TPS | 原版 SGLang 397.87 | 449.00 | 1.129 倍 | 目标 596.81 TPS，仍需缩短 18.07 秒 |
| 融合吞吐／64K／TPS | 原版 SGLang 262.60 | 350.76 | 1.336 倍 | 目标 393.91 TPS，仍需缩短 10.23 秒 |
| 融合吞吐／128K／TPS | 原版 SGLang 156.25 | 214.55 | 1.373 倍 | 目标 234.37 TPS，仍需缩短 12.92 秒 |
| 融合吞吐／256K／TPS | xLLM 109.50 | 150.96 | 1.379 倍 | 目标 164.24 TPS，仍需缩短 17.56 秒 |

倍率按融合输出吞吐除以当档最佳单框架吞吐计算。TTFT 为首字延迟，单位秒。TPOT 为平均每输出 token 耗时，单位毫秒。均值及 P99 采用该次 AISBench 正式窗口的原字段。

| 输入 | 配置 | 输出 TPS | TTFT 均值 | TTFT P99 | TPOT 均值 | TPOT P99 | 正式回执文件 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 32K | 原版 SGLang | 397.87 | 7.733 | 17.312 | 29.7 | 47.9 | `spare-host-stock-four-tier-sqlite.json` |
| 32K | vLLM | 367.75 | 8.701 | 17.858 | 31.3 | 59.9 | `spare-host-vllm-four-tier-sqlite.json` |
| 32K | DeepInfer | 267.04 | 14.862 | 28.688 | 41.8 | 76.6 | `main-host-deepinfer-cold32-any4-sqlite.json` |
| 32K | xLLM | 360.59 | 11.557 | 32.661 | 30.2 | 64.3 | `primary-cold32-separate-shared-prefill-sqlite.json` |
| 32K | 融合 SGLang | 449.00 | 5.309 | 9.869 | 26.5 | 40.9 | `spare-host-four-tier-sqlite.json` |
| 64K | 原版 SGLang | 262.60 | 14.238 | 32.622 | 41.4 | 83.6 | `spare-host-stock-four-tier-sqlite.json` |
| 64K | vLLM | 222.26 | 16.864 | 35.573 | 47.4 | 105.1 | `spare-host-vllm-four-tier-sqlite.json` |
| 64K | DeepInfer | 195.44 | 25.452 | 48.656 | 51.7 | 102.2 | `primary-cold64-prefill-slot-vote-on-sqlite.json` |
| 64K | xLLM | 235.07 | 16.696 | 41.726 | 49.5 | 108.1 | `main-host-xllm-cold64-headroom-decode-off-sqlite.json` |
| 64K | 融合 SGLang | 350.76 | 10.835 | 21.279 | 32.9 | 57.7 | `main-host-sglang-cold64-scoped-megamoe-interval2-qualified.json` |
| 128K | 原版 SGLang | 156.25 | 27.010 | 56.009 | 60.8 | 118.1 | `spare-host-stock-four-tier-sqlite.json` |
| 128K | vLLM | 131.05 | 37.061 | 101.179 | 77.5 | 186.1 | `spare-host-vllm-four-tier-sqlite.json` |
| 128K | DeepInfer | 118.04 | 52.358 | 100.278 | 78.6 | 134.2 | `primary-cold128-any8-candidate-native-cold128.json` |
| 128K | xLLM | 144.03 | 24.582 | 54.839 | 82.3 | 148.8 | `cold128-graph25-sqlite.json` |
| 128K | 融合 SGLang | 214.55 | 19.523 | 40.139 | 50.4 | 97.7 | `spare-host-four-tier-sqlite.json` |
| 256K | 原版 SGLang | 104.24 | 58.045 | 119.094 | 85.9 | 156.3 | `spare-host-stock-four-tier-sqlite.json` |
| 256K | vLLM | 80.06 | 83.731 | 169.367 | 114.6 | 204.8 | `spare-host-vllm-four-tier-sqlite.json` |
| 256K | DeepInfer | 68.96 | 105.840 | 211.053 | 124.3 | 308.8 | `primary-cold256-slot-vote-on-sqlite.json` |
| 256K | xLLM | 109.50 | 48.474 | 104.582 | 94.7 | 195.2 | `main-host-xllm-cold256-seeded-sqlite.json` |
| 256K | 融合 SGLang | 150.96 | 38.682 | 80.406 | 62.6 | 99.2 | `main-host-sglang-cold256-rotated-engram-qualified.json` |

DeepInfer 和 xLLM 的选定回执均带 16 条固定答案及 2 条短正控记录。融合 SGLang 的 64K 和 256K 固定答案在选定矩阵直接索引，32K 和 128K 的固定答案记录见四档质量原件。原版 SGLang 和 vLLM 在本报告中提供性能分母，选定矩阵未绑定固定答案字段。 [融合四档质量原件](https://github.com/wio1997/Inference-Foundry/commit/382e2f21261f6084db042d25ddd00ae295b3067d)

## 5 缺陷及未完成事项

表 06-5 缺陷与复测

| 问题/用例 | 首次表现与影响 | 修改内容及版本 | 复测结果/运行 | 后续要求 |
| --- | --- | --- | --- | --- |
| xLLM 冷 32K | 现有最高值低于同机 vLLM | 基于有效行的共享专家串行计算 | 360.59 对 367.75 TPS，固定答案通过 | 收取原串行方案的派发缓冲复用复验 |
| DeepInfer 冷态四档 | 四档未达到同机 vLLM 参考 | 在长档筛选空槽检查，短档验证紧凑 MC2 | 开启空槽检查的冷 256K 已正式通过质量门禁，短档紧凑 MC2 回退 | 保留已有合格回执，继续降低混跑时延 |
| 融合 SGLang 四档 | 四档融合达到单框架领先，仍低于 1.5 倍 | 原生共享 Verify 的同机复验与图范围调整 | 主验收机冷 64K 原生间隔 1 回退，保持原主矩阵 | 收取原生间隔 2 和小图回退结果 |

## 6 结论与材料索引

阶段数据覆盖同机单机混部、上述冷输入和并发。1.5 倍验收和 DeepInfer 四档领先仍待完成，xLLM 冷 32K 是该引擎的剩余失分项。备用机数据用于配对筛选，主表只采纳主验收机有关记录。

- [主机选定矩阵](main-host-formal-acceptance-selected-configs.json)包含正式回执文件名、原始摘要和逐档判定。
- [主机时间预算](main-host-phase-gap-budget.json)按同一客户端计时拆分等待、混跑及流式。该材料绑定其生成时的矩阵版本。
- [xLLM 单框架](https://github.com/wio1997/Inference-Foundry/tree/xllm-dsv4.1flash1017-910c-261208)及[DeepInfer 单框架](https://github.com/wio1997/Inference-Foundry/tree/deepinfer-dsv4.1flash1017-910c-261208)包含引擎配方、固定答案摘要和失败记录。融合运行入口见[任务分支索引](../../../README.md)。
