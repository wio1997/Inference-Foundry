# 006｜910C QLI mask 与 FuseEP 算子优化

[分支首页](../../README.md) · [源码、完整启动参数和复现](../../reproduction/20261128/README.md) · [逐轮证据](../../reproduction/20261128/measurement/README.md)

在单台 Ascend 910C、同一 1017 W8A8 权重、Engram DRAM 下，对照优化 vLLM-Ascend v0.30.0rc2 A3。AISBench 每档 16 并发，1K 输出，16 条预热、32 条正式。SGLang 主轮在北京时间 2026-11-28 测量，vLLM 对照在 11 月 27 日测量。

| 实际输入 token | SGLang tok/s | vLLM tok/s | 吞吐相对差值 | SGLang / vLLM 平均 TTFT s | SGLang / vLLM 平均 TPOT ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 362.5935 | 350.7759 | +3.37% | 6.97 / 6.38 | 32.5 / 35.5 |
| 65536 | 262.7994 | 243.6421 | +7.86% | 13.15 / 12.66 | 44.2 / 46.3 |
| 131072 | 175.9603 | 133.2989 | +32.00% | 28.80 / 25.47 | 56.1 / 71.2 |
| 262144 | 108.9179 | 105.5731 | +3.17% | 57.13 / 55.57 | 86.4 / 90.0 |

QLI mode2 原先对命中的候选块反复扫描整个 tile 生成成员 mask。现在按候选块号更新同一 mask，保留候选外降级和 top-k 填充语义。221184-token 几何的真机单卡耗时中位数从 26.794 ms 降到 20.686 ms，索引摘要一致。[补丁](../../reproduction/20261128/patches/a3_mode2_mask.patch) · [对照证据](../../reproduction/20261128/component/qli_mode2_result.json)

FuseEP 原先按本地发送行数选合并路径。本地零发送但有大量接收行的 rank 改用现有分组合并，触发条件限 EP16、每 rank 25 个专家、top-k 6、接收容量至少 2048 行。4 个发送 rank 和 12 个零发送 rank 的最慢 rank 单轮中位数从 2.147 ms 降到 1.925 ms，16 个 rank 的输出哈希及逐专家计数完全一致。[补丁](../../reproduction/20261128/patches/fused_ep_peer_combine_v1.patch) · [对照证据](../../reproduction/20261128/component/fuseep_peer_result.json)

256K 正式批次墙时比 vLLM 短 9.53 s。首条完成前短 12.12 s，首条完成到末条提交多 37.38 s，末条提交到末条完成短 34.79 s。分段反映客户端观察到的时间，组件对照量化相应算子的变化。平均 TTFT 四档较高，256K P99 端到端为 242.71 / 229.53 s。四档吞吐结论适用于本轮条件和单批次。
