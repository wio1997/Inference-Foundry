# SGLang / DeepSeek-V4.1-Flash-1017 W8A8 / 910C 双机 1P1D

## TASK-18 · 单机融合及单框架归档

[单机四档阶段测试报告](reproduction/20261208/shared/main-host-benchmark-report.md)汇总主验收机的实际吞吐、首字延迟、每输出 token 耗时和达标情况。

备用机冷 32K 按同一 60 万 KV token 上限实测，8 行回退与 20 行共享组合从 410.31 提高到 462.03 输出 token/s（+12.61%）。固定答案一致，P99 TPOT 从 49.9 降到 45.3 ms。主验收机已排队复验。 [正式配对及复验入口](reproduction/20261205/xllm-a3/sglang-a3-mega-moe/cann93-native-cold32-headroom-qualified.json)

主验收机冷 64K 使用 CANN 9.3 原生共享 Verify，Prefill/Decode 间隔从 1 改为 2 后，吞吐从 261.34 增至 331.03 输出 token/s（+26.67%）。固定答案一致，纯流式缩短 28.33 秒。该档验收沿用同机 350.76 的正式结果。 [间隔对照](reproduction/20261205/xllm-a3/sglang-a3-mega-moe/cann93-primary-cold64-shared-interval2-qualified.json)

冷 32K 的 8 行回退图与 20 行共享图均在 16 个 rank 上实际捕获。该轮预热在 Prefill MegaMoE 分配工作区时耗尽显存。已启动同机对照，两臂都将 KV token 上限从 110 万降至 60 万，并保留 C16 冻结负载。 [捕获、内存与复测回执](reproduction/20261205/xllm-a3/sglang-a3-mega-moe/cann93-native-cold32-aligned-singleton-preflight.json)

当前融合分支保存 SGLang 的重构与验证。冷 256K 的 EP16 MegaMoE 整模对照为 97.70 对原组 105.44 输出 token/s，两组固定答案都是 16/16。此档保留原路由。融合目标以同口径四档正式数据验收。[新配对回执](reproduction/20261205/xllm-a3/sglang-a3-mega-moe/cold256-common-pair-qualified.json)

有界回放适配已在固定 A3 算子上验证 SWA 页表重排。C0/C1/C2 的对齐和非对齐页六组均通过独立 FP32 对照，对齐时可以复用原 KV 页。后续整模需要连接 Prefill 尾段的压缩 KV 全量写入、QLI 索引状态和 DSpark 隐状态输出。[A3 算子回执](reproduction/20261205/xllm-a3/sglang-a3-bounded-replay/a3-swa-rebase-device.json)

候选启动入口现已接入源层全量写入、尾段 QLI 和注意力元数据、还原全量状态。固定镜像的状态夹具通过，整模已启动，等待真实 Prefill、DSpark 和 32K 固定答案结果。[整模预检](reproduction/20261205/xllm-a3/sglang-a3-bounded-replay/a3-tail-model-preflight.json) · [启动入口](reproduction/20261205/xllm-a3/sglang-a3-bounded-replay/run_sglang_a3_tail_smoke.sh)

实际 Prefill 启动暴露了 16 路 TP 通信组与四个注意力 DP 行数的维度差异。候选已通过 16 rank Gloo 交换测试，按注意力 DP rank 校验同组行数再归并。冷 256K 正式使用私有运行目录，在真实冒烟和 32K 固定答案通过后接续。[DP 修正与正式队列](reproduction/20261205/xllm-a3/sglang-a3-bounded-replay/a3-tail-dp-formal-queue.json)

DP 修正后，整模四条生成冒烟通过，16 个 rank 均见证 972→128 行尾段回放和 NPU 验证图启动。32K 固定答案 16/16、短正控 2/2。同机冷 256K 计分进程已接续启动。[整模冒烟和质量回执](reproduction/20261205/xllm-a3/sglang-a3-bounded-replay/a3-tail-model-smoke-qualified.json)

冷 256K 首次计分在预热触发长上下文 QLI 分支时发现运行目录缺少 Python 模块。现按实际部署的 `PYTHONPATH` 复制模块和扩展，已在新服务确认关键导入可解析。冻结输入和有界回放代码沿用，计分待完成。[计分运行目录修复](reproduction/20261205/xllm-a3/sglang-a3-bounded-replay/a3-tail-formal-import-recovery.json)

修复后的冷 256K 已在真实输入上触发 8192→128 行回放，并复用对齐的 SWA 页。计分门禁按检查点的 20 个全跨度层核查 40 组大行数投影，并核对真正执行 8192 行的 C2 QLI。短行数值门禁和冻结评分口径保持。[有界回放计分预检](reproduction/20261205/xllm-a3/sglang-a3-bounded-replay/a3-tail-formal-bounded-readiness.json)

| 分支 | 内容 |
| --- | --- |
| [xLLM 单框架](https://github.com/wio1997/Inference-Foundry/tree/xllm-dsv4.1flash1017-910c-261208) | A3 和 #3011 构建、有效参数、冷态回执及调优过程 |
| [DeepInfer 单框架](https://github.com/wio1997/Inference-Foundry/tree/deepinfer-dsv4.1flash1017-910c-261208) | PR #285 的适配、冷态差距、候选和历史热前缀对照 |

## 010 · xLLM A3 对照准备

已核对 V4.1-1017 权重和 A3 镜像，新增 DRAM Engram 与 E8M0 scale 适配候选。正式压测待验证。见[准备记录与补丁](reproduction/20261205/xllm-a3/README.md)。

## 009 · 2026-11-29 双机对照

Prefill 和 Decode 各用一台 Ascend 910C，每角色 16 个逻辑设备。SGLang 使用四提案和 Prefill 轮询，对照 vLLM 0.32.0（vLLM-Ascend 0.32.0rc1 A3）。两臂均为每角色 attention TP4×DP4、C16、1024 输出 token。

| 输入 | SGLang / vLLM 输出吞吐（tok/s） | 吞吐变化 | 平均 TTFT 变化 | 平均 TPOT 变化 |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 613.03 / 590.35 | +3.84% | −18.59% | +13.82% |
| 64K | 478.55 / 385.66 | +24.09% | −34.33% | +24.07% |
| 128K | 247.87 / 210.67 | +17.66% | −31.09% | +30.30% |
| 256K | 138.22 / 97.34 | +42.00% | −34.93% | +46.81% |

表中变化以匹配的 vLLM 为基线。32K 每臂合并两批，单批吞吐范围重叠。其余长度每臂各一批。有效正式窗口均未观测到新编译。P99 和编译排除记录见完整结果。

[双机完整结果](docs/009-dsv41-1p1d/README.md) · [双机部署、实际参数与压测入口](reproduction/20261129/1p1d/README.md) · [调整时间线](docs/009-dsv41-1p1d/timeline.md)

## 继承的单机历史归档

| 编号 | 对象 | 一句话结论 | 关键数字 | 状态 | 入口 |
|---|---|---|---|---|---|
| 008 | 2026-11-28 单机四提案 SGLang / FlashComm1 稳态对照 | 原生 SGLang 路由、QLI、FuseEP 与 DSpark 保留，四档均领先 | +12.73% / +9.72% / +21.38% / +32.07%；384 条时钟复算 | 四档验收，单批次 | [单机结果、历史和复现](docs/008-width4-steady-comparison/README.md) |
| 007 | vLLM-Ascend 0.32.0rc1 A3 同机对照 | 共用权重及 AISBench 口径，启动共享项按有效语义对齐 | +26.82% / +48.24% / +52.62% / +77.35%；384 条请求 | 四档复算，单批次 | [源码、复现及逐轮证据](docs/007-vllm032rc1-comparison/README.md) |
| 006 | QLI 候选 mask + FuseEP 零发送 rank 合并路径 | 双方四档逐请求复算通过，保留原 SGLang 架构 | +3.37% / +7.86% / +32.00% / +3.17%；主对比 384 条请求，含辅助对照共 576 条 | 四档吞吐领先，单批次 | [源码、复现和证据](docs/006-qli-fuseep-comparison/README.md) |
| 005 | 当前融合MoE/query分片/mHC/采样修复与优化native对照 | 代码/依赖/启动和AISBench入口已归档；当前SG短档落后、长档确认领先 | 相对当前native：−1.42% / −9.39% / +7.92% / +8.51%；22阶段528请求 | 测量有证据，目标未完成；便携重建未重新上板 | [完整复现与参数](docs/005-current-comparison/README.md) |
| 004 | overlap采样惩罚字段契约 | 补回已准备的最小长度/EOS屏蔽；历史吞吐保留，纯算子收益归因受限 | CPU 24用例、实际模型2探针通过；无收益声明 | 正确性局部验证；完整质量/性能目标未验收 | [源码、补丁、证据与边界](docs/004-sampling-contract/README.md) |
| 003 | G42 RMS统计复用；G43 HC行分片 | G42跑完四档；G43仅32K初测有效，完整测试因外部NPU上下文中止 | G42：247.78 / 130.51 / 84.25 / 39.58 token/s；G43 32K：259.86 | G42完整；G43未完成四档及重复性验收 | [源码、参数、结果与边界](docs/003-g42-g43/README.md) |
| 002 | G37 Markov权重加载修复 | 修复草稿权重漏载，四档吞吐低于vLLM | 175.00 / 131.34 / 85.00 / 39.34 token/s | 正式128/128、预热64/64；质量未验收 | [源码与证据](docs/002-g37-markov/README.md) |
| 001 | 初始A3适配，G29/G30 | 保留最初部署和测量；草稿加载不具备后续G37保障 | G30：139.62 / 78.24 / 49.40 / 32.16 token/s | 历史记录 | [原理与边界](docs/001-a3-1017/README.md) |

005 历史归档新增22阶段528条脱敏请求时间证据；与下述1056条历史原件分组，未将其混成一个测量批次。

继承的早期单机归档包括环境、精确版本、完整上游源码与适配源码、依赖构建配方、累计补丁、实际启动参数、AISBench配置及原始测试数据。七次已结束且采用的测量合计**1056条可逐字恢复的请求记录**，包括预热：早期两轮384条、G37四档192条、原生vLLM四档192条及32K重复48条、G42四档192条、G43有效32K初测48条。中止批次不计入有效测量。

[环境与依赖](docs/ENVIRONMENT.md) · [完整上游源码](sources/sglang-d0e354bb7a0a75f2bd72f3724431198abcd9304b.tar.gz) · [补丁](patches) · [实际启动命令](deployment) · [数据恢复与验证](docs/DATA.md)

## 原始 G29/G30 单机归档

这次单机适配和测量使用 8 张物理 910C、16 个逻辑 die、aarch64，权重读取本地 NVMe SSD，Engram 使用主机 DRAM。实测日期为北京时间 **2026-11-12**，归档日期为 **2026-11-13**。

**这是固定 A3 daily 镜像加本分支运行时适配，不能代表原镜像开箱支持 1017。整模型质量、数值等价性、重复性和最优性能尚未验收。** 开启 QKV 融合前后，64 条相同长随机输入的完整预测只有 1 条相同，原因未验证；不能把本次数据作为精度等价或融合收益证明。

| 编号 | 对象 | 一句话结论 | 关键数字 | 状态 | 入口 |
|---|---|---|---|---|---|
| 001 | Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8，SGLang，910C | 完成 DRAM Engram、A3 缓存/算子和 ModelSlim 接入，跑完四档长输入性能测量 | G30 输出吞吐 139.62 / 78.24 / 49.40 / 32.16 token/s；正式 128/128 成功 | 部署与测量已核验；质量待验证 | [原理、改动与边界](docs/001-a3-1017/README.md) |

## 结果

每档 **16 并发、输出 1024 token**；先执行 16 条独立预热请求，再执行 32 条正式请求。每个阶段前清空服务缓存；预热和正式输入独立，radix cache 保持开启。吞吐为整批总输出 token 数除以整批耗时，不是单请求速度。

| 输入 token | G30 输出 token/s | 平均 / P99 TTFT 秒 | 平均 / P99 TPOT 毫秒 | 平均 / P99 E2EL 秒 |
|---:|---:|---:|---:|---:|
| 32768 | 139.6191 | 16.3022 / 22.5677 | 89.0 / 177.7 | 107.3334 / 203.6924 |
| 65536 | 78.2387 | 32.6176 / 46.1618 | 156.5 / 327.8 | 192.7156 / 378.5558 |
| 131072 | 49.4048 | 68.3230 / 94.3979 | 240.4 / 498.7 | 314.2437 / 602.7281 |
| 262144 | 32.1642 | 154.1187 / 204.0010 | 341.2 / 751.1 | 503.1966 / 944.5204 |

[最终 CSV](results/20261112T134338Z/validated_profile_metrics.csv) · [最终指标与原始证据哈希](results/20261112T134338Z/verified_results_all.json) · [独立验收](evidence/original_acceptance/final_acceptance.json) · [G29 基线](results/20261112T124145Z/verified_results_all.json)

## 取用入口

- [环境与精确版本](docs/ENVIRONMENT.md)：镜像标签、digest、源码 commit、观察到的完整 Python 依赖。
- [启动与复现](docs/REPRODUCE.md)：CPU 构建依赖、运行时覆盖、完整启动参数、四档 AISBench 命令。
- [补丁及构建源码](docs/PATCHES.md)：SGLang/SDK 补丁、A3 桥接、三类扩展、算子过滤和 host ABI 重建。
- [数据格式与证据](docs/DATA.md)：原始输入、输出、逐请求记录、时序数据库和无损恢复方法。
- [失败记录和未验证项](docs/LIMITATIONS.md)：OOM、通信缓冲区、质量差异及未开启选项的原因。
- [完整上游源码压缩包](sources/sglang-d0e354bb7a0a75f2bd72f3724431198abcd9304b.tar.gz)；实际运行覆盖文件在 [compat/runtime/g30](compat/runtime/g30)。

离线验档，不启动服务或 NPU：

```bash
python3 scripts/validate_archive.py
```

恢复原始输入及两轮逐请求 JSONL：

```bash
python3 scripts/unpack_data.py --with-results
```

本分支不包含权重和第三方镜像二进制；算子二进制从固定公开依赖镜像提取，构建源码、配方及原实测哈希均保留。服务器地址、登录信息和内部路径已脱敏。测试结束时的健康状态是历史证据，本分支不声称当前仍有在线服务。
