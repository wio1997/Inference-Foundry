# 009 DeepSeek-V4.1-Flash-1017 W8A8 双机 1P1D

实测日期为北京时间 2026-11-29。每角色一台 aarch64 Ascend 910C，单机 8 张物理卡、16 个 64 GiB 逻辑设备。实验继承 2026-11-28 单机四提案方案的模型、负载和算子工件。vLLM 使用上游 0.32.0 和固定的 vLLM-Ascend 0.32.0rc1 A3 镜像。

## 双机 1P1D 同拓扑对照

两框架均为 Prefill 和 Decode 各一台、每角色 attention TP4×DP4、EP16，最大上下文 270336，BF16 KV、128 token 页，固定 C16、1024 输出。每档每臂预热 16 条、计分 32 条。32K 每臂两批，以两批输出总量和计分总时长合并吞吐，均值和 P99 从每臂 64 条 SQLite 时钟重算。SGLang 使用四提案和五验证 token，vLLM 保持历史五草稿 token 配置。[SGLang argv](../../reproduction/20261129/1p1d/evidence/sglang-performance-argv.json) · [轮询 Prefill argv](../../reproduction/20261129/1p1d/evidence/sglang-round-robin-prefill-argv.json) · [vLLM argv](../../reproduction/20261129/1p1d/evidence/native-matched-argv.json)

| 输入 | SGLang / vLLM 输出吞吐 (tok/s) | 吞吐变化 | 平均 TTFT 变化 | P99 TTFT 变化 | 平均 TPOT 变化 | P99 TPOT 变化 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 613.03 / 590.35 | +3.84% | −18.59% | −23.92% | +13.82% | −19.21% |
| 64K | 478.55 / 385.66 | +24.09% | −34.33% | −19.96% | +24.07% | +5.43% |
| 128K | 247.87 / 210.67 | +17.66% | −31.09% | −25.01% | +30.30% | +34.95% |
| 256K | 138.22 / 97.34 | +42.00% | −34.93% | −30.07% | +46.81% | +44.44% |

SGLang 在四档的输出吞吐、平均 TTFT 和 P99 TTFT 均领先，四档平均 TPOT 均高于 vLLM。32K 两框架的单批吞吐范围分别为 576.55–654.44 和 569.37–612.92 tok/s，范围重叠。其余长度每臂各一批，本结论覆盖当前固定输入、负载和两机配置。[32K 合并指标](../../reproduction/20261129/1p1d/evidence/matched-32k-pooled.json)

正式计分共 320 条请求，对应独立预热 160 条。20 个阶段的输入内容、token 数、客户端计时边界及平均和 P99 延迟均离线复核。SGLang 轮询候选每个 Prefill rank 各处理 8 条。vLLM 每个有效批次记录 32 条、每条四个 TP worker 的 KV 搬运完成事件。两机全部计分窗口均未观测到编译活动。[原件 SHA 与复算回执](../../reproduction/20261129/1p1d/evidence/matched-raw-audit.json)

## vLLM TP4/DP4 分批结果

| 输入 | 输出吞吐 (tok/s) | 平均 / P99 TTFT (s) | 平均 / P99 TPOT (ms) | 证据 |
| ---: | ---: | ---: | ---: | --- |
| 32K | 569.3748 | 9.5866 / 18.1589 | 13.2 / 31.2 | [32K](../../reproduction/20261129/1p1d/evidence/vllm-matched-32k.json) |
| 32K 复测 | 612.9221 | 9.5238 / 17.3920 | 11.6 / 17.8 | [32K 复测](../../reproduction/20261129/1p1d/evidence/vllm-matched-32k-repeat.json) |
| 64K | 385.6589 | 22.6286 / 35.8513 | 10.8 / 18.4 | [64K](../../reproduction/20261129/1p1d/evidence/vllm-matched-64k.json) |
| 128K | 210.6656 | 54.2687 / 74.6290 | 9.9 / 18.6 | [128K](../../reproduction/20261129/1p1d/evidence/vllm-matched-128k.json) |
| 256K | 97.3372 | 128.5396 / 166.4782 | 9.4 / 15.3 | [256K](../../reproduction/20261129/1p1d/evidence/vllm-matched-256k.json) |

64K、128K 和 256K 首次正式窗口分别有 24、8、8 个 Prefill 编译工件，三批排除。[编译证据](../../reproduction/20261129/1p1d/evidence/vllm-matched-compile-affected.json)

## SGLang 轮询 Prefill

保留 Decode 进程和四提案参数。四档轮询批次均 32/32 成功，四个 Prefill DP rank 各处理 8 条，计分窗口未观测到编译活动。

| 输入 | 输出吞吐 (tok/s) | 相对 SGLang 原路由 | 平均 / P99 TTFT (s) | 平均 / P99 TPOT (ms) | 证据 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 32K | 654.4416 | +20.54% | 7.7981 / 13.8010 | 14.1 / 19.6 | [32K](../../reproduction/20261129/1p1d/evidence/sglang-rr-32k.json) |
| 64K | 478.5541 | +14.49% | 14.8596 / 28.6965 | 13.4 / 19.4 | [64K](../../reproduction/20261129/1p1d/evidence/sglang-rr-64k.json) |
| 128K | 247.8697 | +33.42% | 37.3970 / 55.9652 | 12.9 / 25.1 | [128K](../../reproduction/20261129/1p1d/evidence/sglang-rr-128k.json) |
| 256K | 138.2208 | +6.87% | 83.6445 / 116.4264 | 13.8 / 22.1 | [256K](../../reproduction/20261129/1p1d/evidence/sglang-rr-256k.json) |

256K 的平均 TTFT 基本持平，P99 TTFT 从 211.9215 s 降至 116.4264 s。128K 的平均 TPOT 从 12.5 ms 增至 12.9 ms，P99 TPOT 从 22.8 ms 增至 25.1 ms。[实际 Prefill argv](../../reproduction/20261129/1p1d/evidence/sglang-round-robin-prefill-argv.json)

32K 同配置复测为 576.5517 tok/s，低于首批 11.90%。两批平均 E2EL 相差约 0.06 s，复测最后完成的请求推迟约 6.76 s，其中该请求相对批次起点晚发出约 2.57 s，其解码用时增加约 4.79 s。两批的平均实测并发为 14.1778 和 12.5228，保留两批的吞吐与延迟。[32K 复测及 SQLite 时钟](../../reproduction/20261129/1p1d/evidence/sglang-rr-32k-repeat.json)

## SGLang TP4/DP4 与原分离路由

| 输入 | 输出吞吐 (tok/s) | 平均 / P99 TTFT (s) | 平均 / P99 TPOT (ms) | 证据 |
| ---: | ---: | ---: | ---: | --- |
| 32K | 542.9113 | 8.1524 / 15.5418 | 16.1 / 38.0 | [32K](../../reproduction/20261129/1p1d/evidence/sglang-32k.json) |
| 64K | 417.9719 | 17.0199 / 42.0088 | 14.1 / 24.2 | [64K](../../reproduction/20261129/1p1d/evidence/sglang-64k.json) |
| 128K | 185.7756 | 45.1401 / 99.2747 | 12.5 / 22.8 | [128K](../../reproduction/20261129/1p1d/evidence/sglang-128k.json) |
| 256K | 129.3318 | 83.7042 / 211.9215 | 14.9 / 29.6 | [256K](../../reproduction/20261129/1p1d/evidence/sglang-256k.json) |

四档 32/32 成功，计分前后在两节点均未观测到编译活动。128K 实际 Prefill 使用 `bootstrap_room` 取模，四个 DP 的工作量分别约为 7、4、7、14 个等长输入。[路由诊断](../../reproduction/20261129/1p1d/evidence/prefill-routing-diagnosis.json)

## vLLM DP8 Decode 参考

| 输入 | vLLM 输出吞吐 (tok/s) | 平均 / P99 TTFT (s) | 平均 / P99 TPOT (ms) | 证据 |
| ---: | ---: | ---: | ---: | --- |
| 32K | 631.0994 | 10.2502 / 17.7159 | 11.4 / 16.4 | [32K](../../reproduction/20261129/1p1d/evidence/vllm-32k.json) |
| 64K | 391.3536 | 22.8839 / 36.0318 | 11.0 / 19.6 | [64K](../../reproduction/20261129/1p1d/evidence/vllm-64k.json) |
| 128K | 206.9611 | 55.4013 / 76.4300 | 10.5 / 24.0 | [128K](../../reproduction/20261129/1p1d/evidence/vllm-128k.json) |
| 256K | 96.9965 | 128.5926 / 166.4261 | 10.0 / 16.2 | [256K](../../reproduction/20261129/1p1d/evidence/vllm-256k.json) |

各档 C16，输出 1024 token，计分 32/32 请求。两角色各 16 个逻辑设备，计分前后未观测到编译活动。每档保留一个合格批次，跨批波动待验证。 [长档首轮编译窗口](../../reproduction/20261129/1p1d/evidence/vllm-compile-affected.json)

- [复现与验收](../../reproduction/20261129/1p1d/README.md) 记录实际启动参数、依赖准备、端到端探针和 AISBench 入口。
- [调整时间线](timeline.md) 记录每次改变的原因、机制、结果及证据。
- [单机历史结果](../008-width4-steady-comparison/README.md) 提供复现输入与参考值。
