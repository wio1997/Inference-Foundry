# 009 DeepSeek-V4.1-Flash-1017 W8A8 双机 1P1D

每角色一台 aarch64 Ascend 910C，单机 8 张物理卡、16 个 64 GiB 逻辑设备。实验继承 2026-11-28 单机四提案方案的模型、负载和算子工件，验证分离部署中的 KV 交接、输出吞吐及尾延迟。vLLM 使用上游 0.32.0 和固定的 vLLM-Ascend 0.32.0rc1 A3 镜像。

**阶段状态** vLLM 1P1D 已通过 32K 正式批次。32/32 成功，输出吞吐 631.0994 tok/s，平均 TTFT 10.2502 s、平均 TPOT 11.4 ms。SGLang 与长档结果待验证。[32K 基线证据](../../reproduction/20261129/1p1d/evidence/vllm-32k.json)

- [复现与验收](../../reproduction/20261129/1p1d/README.md) 记录实际启动参数、依赖准备、端到端探针和 AISBench 入口。
- [调整时间线](timeline.md) 记录每次改变的原因、机制、结果及证据。
- [单机历史结果](../008-width4-steady-comparison/README.md) 提供复现输入与参考值。
