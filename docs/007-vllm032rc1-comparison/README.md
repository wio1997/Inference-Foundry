# 007｜910C 同机对比 vLLM-Ascend 0.32.0rc1 A3

[最新四提案稳态对照](../008-width4-steady-comparison/README.md) · [分支首页](../../README.md) · [源码、实际启动和复现](../../reproduction/20261128/vllm032rc1/README.md) · [逐轮证据](../../reproduction/20261128/vllm032rc1/measurement/rounds.json)

两边共用同机、Eco-Tech DeepSeek-V4.1-Flash-1017 W8A8 权重和 DRAM Engram。AISBench 实际输入 32K、64K、128K、256K，输出 1024，C16。每档 16 条预热、32 条正式，阶段前清缓存。两边 8 对阶段的输入逐请求相同，正式每档 32/32 成功。两臂采集日均为北京时间 2026-11-28。

| 实际输入 token | SGLang tok/s | vLLM tok/s | 吞吐相对差 | 平均 TTFT 秒，SG / vLLM | 平均 TPOT ms/token，SG / vLLM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 365.7955 | 288.4360 | +26.82% | 7.190 / 11.895 | 32.0 / 37.2 |
| 65536 | 256.8397 | 173.2543 | +48.24% | 16.195 / 23.145 | 42.3 / 63.9 |
| 131072 | 162.0507 | 106.1822 | +52.62% | 29.436 / 43.833 | 62.0 / 99.2 |
| 262144 | 111.8921 | 63.0918 | +77.35% | 56.870 / 100.514 | 81.0 / 145.3 |

四档平均和 P99 TTFT、TPOT 都由 SGLang 领先。256K P99 E2EL 为 268.51 / 498.67 秒。聚合输出吞吐按成功生成 token 除以批次墙时。TTFT 从请求发出到首次输出，TPOT 按逐请求 (E2EL−TTFT)/(输出 token−1)，延迟分位按请求、ITL 按客户端流式 chunk 计算。 [完整指标](../../reproduction/20261128/vllm032rc1/measurement/comparison.json)

共享条件按有效语义对齐，包括 4 DP、注意力 TP 宽度 4、每 DP 最大 4 路、270336 上下文、BF16 KV 参数、128 token 页、显存比例参数 0.93、DSpark 五个草稿 token、前缀缓存和 decode 图。SGLang 生效分块预填充为 8192，vLLM 每 DP 调度上限 8192 token，后者可包含 decode。vLLM 使用 Model Runner V2、SWA bounded replay、fused MC2 和 Engram/DSA 重叠，按 A3 约束关闭 FlashComm1。SGLang 使用自身调度及已验证 QLI/FuseEP。 [完整对齐清单](../../reproduction/20261128/vllm032rc1/alignment-contract.json)

256K 批次中，SGLang 首条完成前较 vLLM 缩短 83.28 秒，首条完成到末条提交缩短 120.85 秒，末条提交到末条完成缩短 22.39 秒。这是客户端墙时分解。[分段复算](../../reproduction/20261128/vllm032rc1/measurement/client-wall-windows.json) · [既有算子组件证据](../../reproduction/20261128/component/)

结论适用于已记录的两套部署和每臂每档一个正式批次。跨批波动及整模质量待验证。前一轮的对照版本、执行路径与调度配置另有[独立记录](../006-qli-fuseep-comparison/README.md)。
