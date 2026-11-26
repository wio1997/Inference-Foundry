# SGLang · DeepSeek-V4.1-Flash W4A8 · Ascend 910B P/D

本分支归档 SGLang Ascend daily A2 在 910B1 上的模型接入、性能优化、部署校验和 AISBench 结果。vLLM Ascend 的部署和原始测量在[配套分支](https://github.com/wio1997/Inference-Foundry/tree/vllm-deepseek-v41flash-w4a8-910b-pd)，本文的跨框架数字均指各轮核对过的同输入对照。

**2026-11-26 正式结果摘要。** 32K 冷测整轮耗时 **693.46 秒 / 80.20 秒（8.65 倍）**，热重放 **252.70 秒 / 41.16 秒（6.14 倍）**，均为 SGLang / vLLM。早期冷测诊断观察到 **69.09 倍**。从权重和 P/D 接入，到 FP4 索引、图优化及热缓存修复的全过程，见[适配与优化路线](docs/052-adaptation-optimization-roadmap.md)。

## 当前正式成绩

Ascend 910B1 AArch64，Prefill 和 Decode 各 8 卡，DeepSeek-V4.1-Flash W4A8。AISBench 并发 16，每条输出 1,024 token，每个正式阶段 32 条。vLLM 参考版本为 `0.32.0rc1`。表中均按 **SGLang / vLLM** 排列。

| 场景 | 平均 TTFT（秒） | 平均 TPOT（ms/token） | 整轮耗时（秒） | 输出吞吐（token/s） | 证据 |
| --- | ---: | ---: | ---: | ---: | --- |
| 32K 冷测 | 209.48 / 22.39 | 59.7 / 10.4 | **693.46 / 80.20** | 47.25 / 408.60 | [冷测](evidence/PD_32K_G1505/G1931_triple_FP4_matched_cold_AISBench.json) |
| 32K 热重放 | 5.65 / 2.19 | 113.2 / 13.7 | **252.70 / 41.16** | 129.67 / 796.19 | [热重放](evidence/PD_32K_G1505/G1931_triple_FP4_matched_hot_AISBench_and_release.json) |
| 64K 冷测 | 586.10 / 51.51 | 132.7 / 9.3 | 1,841.52 / 153.94 | 17.79 / 212.86 | [冷测](evidence/PD_32K_G1505/G1665_64K_formal_cold_vllm_matched_and_scheduler_attribution.json) |
| 64K 同输入重放 | 584.96 / 51.63 | 134.1 / 9.2 | 1,842.80 / 153.45 | 17.78 / 213.55 | [重放](evidence/PD_32K_G1505/G1665_64K_formal_same_input_replay_and_full_pair.json) |

32K 冷测两端 Prefill 零命中，重放两端均命中 1,044,480 token。64K 两个阶段均为零 Prefill 命中。128K 和 256K 的当前正式成对结果待验收。完整 GSM8K 质量结论按运行代次保留，[历史质量结果](evidence/PD_32K_G1505/G1651_G1654_32K_runtime_parity_and_historical_GSM8K_scope.json)绑定历史部署。

## 阅读入口

| 要查什么 | 从哪里开始 |
| --- | --- |
| 适配了什么、解决了哪些启动与正确性问题 | [模型接入、KV 布局、P/D 和精度修复](docs/052-adaptation-optimization-roadmap.md#模型适配与正确性) |
| 69.09 倍到 8.65 倍经过哪些阶段 | [同输入整轮对照时间线](docs/052-adaptation-optimization-roadmap.md#32k-整轮对照时间线) |
| 每个算子或 Decode 步省了多少 | [单项优化记录](docs/052-adaptation-optimization-roadmap.md#单项优化与实测步长) |
| 环境、模型和配置 | [复现索引](docs/052-adaptation-optimization-roadmap.md#环境与复现入口) · [权重文件](metadata/pinned_files.json) · [量化](metadata/quantization_summary.json) · [镜像源码](evidence/source_provenance.json) |
| 64K 诊断、失败候选和当前缺口 | [诊断与验收边界](docs/052-adaptation-optimization-roadmap.md#诊断与验收边界) |
| 早期过程和所有历史入口 | [历史 README 快照](https://github.com/wio1997/Inference-Foundry/blob/40a655875bd5f8fa2d4c1769a4ff179d681bc1d3/README.md) · [P/D 运行记录](docs/049-SGLang-vLLM-runtime-alignment.md) |
| 后续适配和性能提交怎么写 | [分支约定](AGENTS.md) · [优化记录模板](docs/053-optimization-record-template.md) |

离线档案检查使用 `python3 scripts/validate_deployment_evidence.py` 和 `python3 scripts/validate_components.py`。服务、质量和性能结论以对应实测回执为准。
