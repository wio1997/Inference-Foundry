# 009 DeepSeek-V4.1-Flash-1017 W8A8 双机 1P1D

每角色一台 aarch64 Ascend 910C，单机 8 张物理卡、16 个 64 GiB 逻辑设备。实验继承 2026-11-28 单机四提案方案的模型、负载和算子工件，验证分离部署中的 KV 交接、输出吞吐及尾延迟。vLLM 使用上游 0.32.0 和固定的 vLLM-Ascend 0.32.0rc1 A3 镜像。

**阶段状态** SGLang 首套四档稳态已完成，轮询 Prefill 的 32K 和 128K 已完成。正在验证轮询的 64K 和 256K，同拓扑的 vLLM 待测。

## SGLang 轮询 Prefill

保留 Decode 进程和四提案参数。两个轮询批次均 32/32 成功，四个 Prefill DP rank 各处理 8 条，计分窗口未观测到编译活动。每档一批，跨批波动待验证。

| 输入 | 输出吞吐 (tok/s) | 相对 SGLang 原路由 | 平均 / P99 TTFT (s) | 平均 / P99 TPOT (ms) | 证据 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 32K | 654.4416 | +20.54% | 7.7981 / 13.8010 | 14.1 / 19.6 | [32K](../../reproduction/20261129/1p1d/evidence/sglang-rr-32k.json) |
| 128K | 247.8697 | +33.42% | 37.3970 / 55.9652 | 12.9 / 25.1 | [128K](../../reproduction/20261129/1p1d/evidence/sglang-rr-128k.json) |

128K 的 P99 TTFT 从 99.2747 s 降至 55.9652 s，平均 TPOT 从 12.5 ms 增至 12.9 ms，P99 TPOT 从 22.8 ms 增至 25.1 ms。[实际 Prefill argv](../../reproduction/20261129/1p1d/evidence/sglang-round-robin-prefill-argv.json)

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
