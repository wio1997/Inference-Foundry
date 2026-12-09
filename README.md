# xLLM · DeepSeek-V4.1-Flash-1017 W8A8 · 昇腾 910C

这里归档 TASK-18 的 xLLM 单框架调优。#3011 冷 32K 在同机测到 321.07 输出 token/s，四提案 vLLM 为 320.57，固定答案正确 16/16。这是一次合格对照，首字及 P99 TPOT 仍有差距。

主验收机冷 32K 的串行有效行方案为 360.59 输出 token/s，同机 vLLM 为 367.75。复用派发缓冲后固定答案一致，吞吐降至 293.13（−18.71%），32 条正式请求的验词轮数从 9,272 增至 10,197。原串行复测为 308.27，固定答案一致。两次串行结果相差 52.31 TPS，验收矩阵仍列最高合格观测 360.59。 [串行复测](reproduction/20261205/xllm-a3/xllm-pr3011-native/primary-cold32-serial-shared-repeat-qualified.json) [派发缓冲对照](reproduction/20261205/xllm-a3/xllm-pr3011-native/primary-cold32-reuse-dispatch-qualified.json) · [服务端验词计数](reproduction/20261205/xllm-a3/xllm-pr3011-native/primary-cold32-reuse-dispatch-speculation-counts.json)

两次串行冷 32K 正式的 32 条输入逐字节相同，服务端温度均为 0，32 条长输出均有差异，共同前缀中位数为 2 字符。现已接续短输出 C1/C16 对照。 [真实输入及输出复算](reproduction/20261205/xllm-a3/xllm-pr3011-native/primary-cold32-payload-repeat-qualified.json)

短输出诊断的重复轮命中了 32512 token 前缀，触发冷态门禁。关闭前缀后，40 条短请求全部通过。C1 的 4 对和 C16 的 16 对输出仍全部不同。已排入单 token 诊断。 [无缓存诊断回执](reproduction/20261205/xllm-a3/xllm-pr3011-native/primary-cold32-prefix-diagnostic-no-cache-qualified.json) [缓存命中和恢复入口](reproduction/20261205/xllm-a3/xllm-pr3011-native/primary-cold32-prefix-diagnostic-cold-cache-recovery.json)

| 入口 | 内容 |
| --- | --- |
| [复现环境与启动步骤](docs/task-18-xllm/REPRODUCTION.md) | 官方 A3 镜像、精确源码与运行包、512 行 Engram 门控、冷负载和核查命令 |
| [测试报告](docs/task-18-xllm/RESULTS.md) | 正式结果、同机参考、两次冷 32K 的波动与有效范围 |
| [调优与失败证据](reproduction/20261205/xllm-a3/xllm-pr3011-native/) | 原生构建、内存恢复、图执行、冷启动、输入和固定答案回执 |
| [历史调度和内核记录](reproduction/20261205/xllm-a3/xllm-colocated-dp-budget/) | 分组调度、索引、稀疏注意力和旧版尝试的代码与实测 |
