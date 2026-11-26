# 910B P/D 适配与优化路线

**归档截至 2026-11-26。** 32K 冷测的历史整轮耗时比从 **69.09 倍降到 8.65 倍**，最新正式热重放为 **6.14 倍**。早期主要压缩 Decode FP4 索引评分与稀疏注意力的执行成本，后期通过扩容修复热重放的 Prefill 零命中。32K/64K 已有正式成对数据，128K/256K 和当前运行版本的全量质量验收仍待补齐。[正式冷测](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_cold_AISBench.json) · [正式热重放](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_hot_AISBench_and_release.json)

## 模型适配与正确性

| 阶段 | 问题和改动 | 验收进展及原始入口 |
| --- | --- | --- |
| 模型、权重和运行栈 | 固定 1017 W4A8 权重、ModelSlim 加载、target/draft 配置及 A2 镜像。为 910B 补齐 Engram、mHC、RoPE 和路由依赖。 | [适配契约](001-adaptation-contract.md) · [Engram 接入](006-SGLang-INT8-Engram-integration.md) · [初次完整装载与 P/D 启动](007-full-model-PD-readiness.md) · [A2 上游支持范围](031-current-Ascend-daily-support-scope.md) |
| C1/C2 与分页 KV | 按低压缩比重建页表、逻辑地址和物理槽位，接入 C1/C2 压缩器、FP4 索引读写和 NPU attention 元数据。 | [缓存字节预算](008-KV-byte-budget-and-C1-C2-contract.md) · [FP64 数值与图组件](009-C1-C2-sparse-attention-component.md) · [FP4 数学路径](011-native-C1-C2-FP4-math.md) · [索引池](012-native-FP4-index-pool.md) · [注意力后端](014-native-backend-metadata-attention-integration.md) |
| P/D、DSPARK 和图回放 | 补齐 target/draft 的 RoPE、通信 dtype、图工作区、Radix 前缀映射与 KV 握手。 | [图工作区](024-full-graph-workspace-memory.md) · [草稿 RoPE](025-native-draft-rope-dispatch.md) · [混合通信](026-native-mixed-target-draft-dispatch.md) · [完整图与前缀布局](027-full-target-draft-graphs-and-radix-layout.md) · [P/D 握手反例](041-ring8-physical-contract-and-native-DSPARK-handshake.md) |
| 输出质量修复 | 用同输入原生对照、串行和 eager 诊断定位首层 query 归一化差异。按模型配置决定是否归一化，再恢复 P/D。 | [同题 logprob 对照](045-same16-native-control-and-logprob-AB.md) · [首层归因](047-first-layer-query-normalization-mismatch.md) · [C16 验证与 P/D 恢复](048-query-policy-C16-quality-and-PD-restoration.md) |
| 实测基线与归因 | 固定请求顺序、真实用量、缓存计数、编译快照和请求时钟。对比正式轮时保留诊断、拒绝和通过的记录。 | [P/D 配置及早期实测](049-SGLang-vLLM-runtime-alignment.md) · [32K 正式时钟与指标](../evidence/PD_32K_G1505/G1776_32K_cold_hot_same_inputs_and_component_queue_recovery.json) |

## 32K 整轮对照时间线

固定口径为 910B1 AArch64、8P+8D、DeepSeek-V4.1-Flash W4A8，AISBench 32,768 输入、C16、1,024 输出、正式轮各 32 条。耗时倍数为 SGLang ÷ vLLM。各对照组内核对了请求顺序，早期组与后期组使用过不同冻结请求集。G1776、G1821、G1871 和 G1931 使用同一份冻结请求和 vLLM Ascend 0.32.0rc1 对照。

| 轮次 | 改动与验证状态 | SGLang 冷测（秒） | vLLM 冷测（秒） | 冷测耗时比 | 证据 |
| --- | --- | ---: | ---: | ---: | --- |
| G1515 | 早期诊断。SGLang Prefill 编译稳定性拒绝，保留历史观察值 | 5,696.88 | 82.46 | **69.09×** | [配对复算](../evidence/PD_32K_G1505/G1651_32K_progress_two_historical_pairs_and_current_dispatch.json) · [拒绝回执](../evidence/PD_32K_G1505/G1515_32K_terminal_prefill_compile_rejected.json) |
| G1554 | 改善编译稳定性后通过 SGLang 冷热验收。该归档提供单框架结果 | 4,810.11 | — | — | [原始时钟](../evidence/PD_32K_G1505/G1554_formal_32K_accepted_cold_hot_original_clocks.json) |
| G1638 | C1 候选精算、发布和消费层优化、稀疏注意力缩网格及 Prefill 路径累计接入。vLLM 编译验收拒绝，保留诊断结果 | 880.64 | 82.44 | **10.68×** | [配对复算](../evidence/PD_32K_G1505/G1651_32K_progress_two_historical_pairs_and_current_dispatch.json) |
| G1651 | C2 增加可复用的 BF16 索引视图，双方正式验收通过 | 838.36 | 80.21 | **10.45×** | [双方验收](../evidence/PD_32K_G1505/G1651_G1654_32K_formal_gap_and_chunk_successor.json) · [SGLang 指标](../evidence/PD_32K_G1505/G1651_32K_cold_hot_accepted_and_vllm_resources_released.json) |
| G1776 | 新冻结批次，含 Prefill 请求几何复用。热重放 SGLang 零命中，冷测是双方零前缀命中 | 807.30 | 80.20 | **10.07×** | [每端指标及缓存计数](../evidence/PD_32K_G1505/G1776_32K_cold_hot_same_inputs_and_component_queue_recovery.json) |
| G1821 | C1/C2 快路径扩到 Q48/Q72，冷测整轮少 121.06 秒，平均 TPOT 从 149.3 降到 93.2 ms | 686.25 | 80.20 | **8.56×** | [同输入冷、热对照](../evidence/PD_32K_G1505/G1821_32K_formal_cold_hot_accepted_and_matched.json) |
| G1871 | Prefill 容量从 622,592 增到 1,056,768 token。32K 热重放从零命中恢复至 1,044,480 token | 717.88 | 80.20 | **8.95×** | [容量与冷热对照](../evidence/PD_32K_G1505/G1871_32K_capacity_formal_hot_complete_all_prefixes_resident.json) |
| G1931 | 第 20 层 FP4 从双行复用改为三行复用。冷热各 32/32 成功 | 693.46 | 80.20 | **8.65×** | [冷测](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_cold_AISBench.json) · [热重放](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_hot_AISBench_and_release.json) |

G1821→G1871 修复了热重放的容量条件，SGLang 耗时从 **683.30 降到 272.37 秒**。G1931 进一步降到 **252.70 秒**，vLLM 为 **41.16 秒**。当前两边热重放的 Prefill 命中量一致，平均 TPOT 为 **113.2 / 13.7 ms（8.26 倍）**。当前冷测平均 TTFT 为 **209.48 / 22.39 秒（9.36 倍）**。[热重放配对](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_hot_AISBench_and_release.json)

## 单项优化与实测步长

Q24、Q48、Q72、Q96 指目标验证图的 query 行数。VERIFY 是目标模型验证草稿的设备图。算子区间、整图区间、请求区间和整轮耗时各有独立计时边界，跨行累加会重复计算。正式分数与诊断按各自的缓存、编译和正确性条件解释。

| 优化项 | 原实现 → 改动后 | 实测节省与适用范围 | 源码及证据 |
| --- | --- | --- | --- |
| Prefill 编译稳定性 | TopK/SWA 搜索上界采用编译期展开 → 编译产物包含运行时循环 | 后续正式轮 P/D 编译文件稳定。单项编译耗时节省未独立量化 | [实际 IR 与缓存清单](../evidence/PD_32K_G1505/G1554_Prefill_combiner_actual_compiled_runtime_loop.json) |
| C2 原生 BF16 索引筛选 | FP4 参考 **563.42→32.48 ms**，候选含 packed 页展开 | 单卡筛选路径省 **530.94 ms（94.2%）**。直接用 BF16 或 INT8 替代最终 FP4 排序存在选槽差异，服务路径保留 FP4 精算 | [单卡 A/B](../evidence/PD_32K_G1505/G1531_32K_A2_prefill_and_native_decode_components.json) · [选槽差异](../evidence/PD_32K_G1505/G1560_910C_indexer_transfer_and_C1_split_matrix.json) |
| C1 两阶段候选精算 | 全量 FP4 打分 → BF16 筛 2,048 个候选，再用原 FP4 公式精算。Q96 **1,163.99→267.95 ms** | 单卡省 **896.04 ms（77.0%）**，Q24–Q96 提速 2.18–4.34 倍。八卡影子选槽一致后接入实际输出 | [重评分源码](../code/SG_32K_C1_shortlist_G1583/c1_fp4_shortlist_rescore.py) · [单卡](../evidence/PD_32K_G1505/G1582_C1_native_FP4_shortlist_component.json) · [八卡验收](../evidence/PD_32K_G1505/G1583_C1_shortlist_real_P_D_terminal.json) · [启用范围](../code/SG_32K_C1_shortlist_G1583/active_output/c1_fast_path_admission.json) · [正式输出图](../evidence/PD_32K_G1505/G1584_C1_active_Decode_graph.json) |
| C1 第 20 层发布打分 | 循环内重复加载 query/权重 → 移到循环外。算子 **1,455→139 ms** | 满批 VERIFY 图 **3,564→2,145 ms**，省 **1,419 ms（39.8%）**。八卡同输入缓存诊断 | [发布源码](../code/SG_32K_FP4_paged_G1608/publisher_fp4.py) · [设备轨迹](../evidence/PD_32K_G1505/G1604_32K_Decode_publisher_and_timeout_readback.json) |
| C1 四个消费层精算 | 第 24、28、32、36 层复用循环外加载 | 单路 VERIFY **3,028→1,116 ms（−63.1%）**，满批 **2,145→1,841 ms（−14.2%）**。同输入 280 秒内完成数从 12/16 到 16/16 | [消费层测量](../evidence/PD_32K_G1505/G1608_32K_Decode_consumer_profile_comparison.json) |
| Decode 稀疏注意力缩网格 | 按物理头宽发射 → 只计算下游消费的头 | 满批稀疏注意力 **995→125 ms（−87.4%）**，图内核心计算 **1,714→850 ms**。短测请求耗时中位数 **199.59→204.47 秒** | [设备和请求对照](../evidence/PD_32K_G1505/G1636_32K_compact_Decode_short_result_and_formal_gate.json) |
| Prefill 原生 MLA、两段 TopK、按头回退 | 选中路径使用原生 MLA，512 项排序拆成两半再精确合并，未通过数值校验的头回退 | 512 行排序组件 **25.13→4.13 ms**。同输入单请求 TTFT **37.56→20.91 秒（−44.3%）**，两次首 token ID 有差异 | [MLA 单卡](../evidence/PD_32K_G1505/G1545_32K_Prefill_910B_vendor_MLA_CANN91_device.json) · [排序源码](../code/SG_32K_Prefill_sort_G1615/prefill_sort_write.py) · [写回 A/B](../evidence/PD_32K_G1505/G1615_32K_Prefill_two_half_sort_component.json) · [按头回退](../evidence/PD_32K_G1505/G1632_32K_head_fallback_compiler_stability_and_G1636_handoff.json) |
| C2 持久化 BF16 索引视图 | 调用时展开 → 在 KV 写入和 P/D 导入时维护，可重复读取 | 同输入缓存 C16/O96 的首包后请求中位耗时 **137.68→116.65 秒（−15.3%）** | [视图维护源码](../code/SG_32K_FP4_index_view_G1649/serving_fp4_index_view.py) · [短测与输出边界](../evidence/PD_32K_G1505/G1651_32K_C16_O96_C2_BF16_view_diagnostic_result.json) |
| C1 页展开共享与 C2 gather 精确重评分 | 四个 C1 消费层共享一次展开。C2 只收集入围位置再重评分 | Q96 满批 VERIFY **877.58→681.40 ms（只改 C1）**、**722.70 ms（只改 C2）**、**539.36 ms（合用，−38.5%）**。比较窗口覆盖八卡 | [C1 源码](../code/SG_32K_C1_shared_BF16_G1666/c1_forward_view.py) · [C2 源码](../code/SG_32K_C2_BF16_rescore_G1667/c2_bf16_gathered_rescore.py) · [单项轨迹](../evidence/PD_32K_G1505/G1702_C2_graph_residual_and_parallel_device_components.json) · [组合轨迹](../evidence/PD_32K_G1505/G1706_combined_32K_and_Prefill_shortlist_verified.json) |
| C1/C2 扩到 Q48/Q72 | 扩展共享展开和 gather 重评分的图形状准入 | 同输入正式冷测 **807.30→686.25 秒（−15.0%）**，平均 TPOT **149.3→93.2 ms（−37.6%）** | [组件对照](../evidence/PD_32K_G1505/G1777_prefill_fusion_gate_and_decode_mid_bucket_hardware.json) · [正式分数](../evidence/PD_32K_G1505/G1821_32K_formal_cold_hot_accepted_and_matched.json) |
| Prefill 前缀池扩容 | **622,592→1,056,768 token**，SWA 池保持 49,536 token | 同输入热整轮 **683.30→272.37 秒（−60.1%）**。同批冷测 **686.25→717.88 秒（+4.6%）** | [实际容量](../evidence/PD_32K_G1505/G1855_32K_capacity_gate_and_first_warmup_issued.json) · [冷测](../evidence/PD_32K_G1505/G1870_32K_capacity_formal_cold_matched_clock_comparison.json) · [正式重放](../evidence/PD_32K_G1505/G1871_32K_capacity_formal_hot_complete_all_prefixes_resident.json) |
| 第 20 层 FP4 双行改三行复用 | 保持相同发布契约，增大同请求 query 的复用单位 | 同缓存热测 **272.37→252.70 秒（−7.2%）**，TPOT **119.2→113.2 ms（−5.0%）**。采样步时 **625→600 ms** 的差值落在日志计时不确定范围内 | [双行源码](../code/SG_32K_FP4_paged_G1608/paired_publisher_fp4.py) · [三行源码](../code/SG_32K_FP4_paged_G1608/triple_publisher_fp4.py) · [正式指标](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_hot_AISBench_and_release.json) |

## 环境与复现入口

| 要固定的条件 | 当前测量口径与文件 |
| --- | --- |
| 硬件与拓扑 | Ascend 910B1 AArch64，P、D 独立服务，各 8 卡，分时运行两框架。测量阶段固定角色身份及该轮源码 |
| 模型 | DeepSeek-V4.1-Flash 1017 W4A8，采用固定权重文件和 tokenizer。[权重清单](../metadata/pinned_files.json) · [模型配置](../metadata/config.json) · [量化摘要](../metadata/quantization_summary.json) |
| 依赖、启动选项 | SGLang Ascend daily A2、CANN 9.1.0。P/D TP8、EP8，P 分块 8192，D full graph，DSPARK 和前缀缓存。原生参考 vLLM Ascend 0.32.0rc1。[镜像和源码来源](../evidence/source_provenance.json) · [实测参数回读及 DSPARK 字段语义](../evidence/PD_32K_G1505/G1651_G1654_32K_runtime_parity_and_historical_GSM8K_scope.json) |
| AISBench 顺序 | 五轮各 16 条独立预热，正式 32 条冷测，再按同一顺序重放。核对逐请求输入 32,768 或 65,536 token、输出 1,024 token、并发 16、命中计数及 P/D 编译快照。[冻结数据核验](029-CPU-client-readonly-dataset-revalidation.md) · [正式验收和摘要 SHA](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_hot_AISBench_and_release.json) |
| 源码使用 | 上表的源码链接是各优化项的实际实现入口。完整部署需使用匹配代次的源码、挂载、启动参数和角色清单。[G1931 冷测源码指纹](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_cold_AISBench.json) · [历史 P/D 部署链](049-SGLang-vLLM-runtime-alignment.md) |

分支中的可公开证据是采用轮次的摘要、输入及原始输出校验值和局部源码。独立机器上的整套部署复现仍需核对上述代次、完整权重、镜像和部署清单。

## 诊断与验收边界

- **32K 冷测首 token**仍是首要缺口。G1931 Prefill 处理 128 个无缓存的 8K 批次。每批执行、排队与交接的比例要由对齐形状的设备和请求时钟拆解。[G1931 冷测](../evidence/PD_32K_G1505/G1931_triple_FP4_matched_cold_AISBench.json)
- **32K 原生 C2**在单卡通过了快路径和回退验证，整模型短测热重放中位耗时 **108.89→116.01 秒**，原配置复测也存在输出文本差异。正式采纳待性能与质量复核。[C2 单卡](../evidence/PD_32K_G1505/G1935_native_C2_stock_fallback_device_results.json) · [整机短测](../evidence/PD_32K_G1505/G1937_native_C2_pilot_and_stock_repeatability.json)
- **64K 单请求图桶**在八卡把目标验证图从 24 行缩到 6 行、草稿图从 40 行缩到 5 行。两组短测的首片段后耗时中位数均升高，原配置复测也发生文本变化。[八卡捕获](../evidence/PD_32K_G1505/G1951_64K_B1_full_model_graph_capture_all_ranks.json) · [基线复测和时间取舍](../evidence/PD_32K_G1505/G1962_64K_two_stock_cohorts_B1_timing_tradeoffs_and_release.json)
- **64K Prefill bitonic 写回**在匹配的后续六个分块里，rank 0 两个 writer 算子区间并集从 **1.477→0.640 秒**。单请求含采集的端到端时间同时增加约 **6.13 秒**，正式收益待测。[实际命中、首块与算子轨迹](../evidence/PD_32K_G1505/G1975_64K_bitonic_serving_and_writer_comparison.json)
- **质量**沿用绑定具体部署的结果。历史同题 GSM8K 为 SGLang **1,262/1,319**、vLLM **1,269/1,319**。该批次的模型质量范围见[历史同题证据](../evidence/PD_32K_G1505/G1651_G1654_32K_runtime_parity_and_historical_GSM8K_scope.json)。

后续记录按[提交模板](053-optimization-record-template.md)追加证据，路线表只更新已经改变结论的阶段和条目。
