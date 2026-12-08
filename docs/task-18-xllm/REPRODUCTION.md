# xLLM #3011 昇腾 910C 复现入口

当前入口对应单机 8 张 910C 物理卡、16 个逻辑设备，ARM64，TP4×DP4、EP16、CP1。目标权重是 Eco-Tech DeepSeek-V4.1-Flash-1017 W8A8。正式负载固定 32K、64K、128K、256K，输出 1024，客户端并发 16，每档 16 次预热和 32 次计分。四个 DSpark 提案、ACLGraph、FlashComm1、INT8 索引缓存、Engram CPU offload、8192 单请求分块及 32768 全局 token 预算随运行核对。

## 版本与输入

- A3 开发镜像的标签为 `quay.io/xllm-ai/xllm:latest-a3-arm64`。本次固定 OCI manifest `sha256:44f3ca5ed6fddc5c970b4866179095dd646ab4fe875fe4935696ea3c6a7f2f22`，Docker image ID `sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c`。原生包使用 CANN 9.3.0.P256。[镜像校验](../../reproduction/20261205/xllm-a3/xllm-a3-official-image-tag-refresh-20261206.json)
- xLLM 引擎取上游 PR #3011 的 `583d5e69182c2958107360246f6301bc94045c0d`，Git tree `874c35959cdcfbf8c838a9739dd833414cf5948b`。运行包清单包含 1809 项，清单 SHA-256 `9c5ba7967051ca53fc46c1f59a7b1444d3af3a2510614499a1db2796fcba9bbf`。原生引擎、依赖缓存和模型本体由有权访问的执行环境提供。[上游 PR](https://github.com/xLLM-AI/xllm/pull/3011) · [编译入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/build_a3_engine.sh) · [封包入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/stage_serving_package.sh)
- 服务阶段按权重索引、配置和 tokenizer 摘要核对。AISBench 客户端 image ID `sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76`。原始输入、客户端配置和分析工具以 Foundry 的宽度 4 稳态复现为来源。用工作根的 `datasets-verified`、`aisbench-tools`、`aisbench-xllm-configs` 和 `log/datasets-verified.tsv` 接入已验资产。`log/data-contract.exit` 必须来自真实输入校验。[冻结输入依据](../../reproduction/20261205/xllm-a3/verified-inputs-and-probe.json) · [参考复现目录](https://github.com/wio1997/Inference-Foundry/tree/73a504699c908c2a4b51d2bc4f86af0baf30736b/reproduction/20261128/width4-steady)

## 已准备运行包的同机入口

下面命令在已授权 910C 节点执行。`TASK_ROOT` 指向放好脚本、客户端资产和已校验运行包的任务根；`MODEL` 为同一冻结权重目录；`POOL`、`LEGACY` 使用设备协调方提供的既有锁目录。冷 32K 另有仅编译缓存复制的复验路径，其流程依赖已有一次同包实测预热。

```bash
repo=$PWD
src="$repo/reproduction/20261205/xllm-a3"
cd "$TASK_ROOT"
mkdir -p reference-images
bash "$src/xllm-pr3011-native/stage_serving_package.sh" \
  "$ENGINE_BUILD" "$TASK_ROOT/reference-images/xllm-a3-pr3011"
mkdir -p engram-overlay
python3 "$src/xllm-pr3011-native/prepare_pr3011_engram_gate.py" \
  "$TASK_ROOT/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v41_engram.py" \
  "$TASK_ROOT/engram-overlay/deepseek_v41_engram.py"
export XLLM_RUNTIME_PROFILE=pr3011
export TASK18_LEGACY_NPU_LOCK_DIR="$LEGACY"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$TASK_ROOT/engram-overlay/deepseek_v41_engram.py"
bash ./run_xllm_cann93_bench.sh "$MODEL" "$POOL" "$TASK_ROOT/log/benchmark.lock" 32768
```

`run_xllm_cann93_bench.sh` 以自身所在目录作为任务根。把本分支根运行脚本和相应依赖放在同一个已准备的 `TASK_ROOT` 中，保留文件相对位置。正式结果从活跃运行指针下的 `aisbench/formal_<length>_validated.json` 与 SQLite 复算；冷前缀、长度、输出、编译变化和设备归属分别核对。固定答案从计时结束后生成的 `fixed-answer-<length>.json` 读取。后续长度可使用对应已配对节点的独立接续入口。[正式入口](../../reproduction/20261205/xllm-a3/run_xllm_cann93_bench.sh) · [种子复验入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_seeded_cold32.sh) · [独立复算](../../reproduction/20261205/xllm-a3/export_xllm_formal_timeline.py)

## 调优路线和回退

冷 128K 接续使用[两进程入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_cold_tier.sh)。第一个进程使用同一冻结预热输入执行一次 C16×16，核对零前缀命中后结束。第二个进程只接收该轮产生的 Triton 编译文件，再执行正常预热、32 条正式测试和计时后质量检查。两个阶段的实际运行目录由 `warmup/run.path` 和 `formal/run.path` 记录，`tier.exit` 记录整体退出码。[启动回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold128-two-process-started.json)

调用入口前，在任务根下创建 `pr3011-cold-tier.*` 目录，并创建其 `warmup` 子目录。将新版 `run_xllm_aisbench.py` 放入 `warmup`，将已有的 `stage_triton_warmup_seed.py` 和输入 SHA 清单放入阶段目录。按顺序向入口传入任务根、阶段目录、位于任务根的新版正式启动脚本、模型、设备锁、兼容锁、Engram 门控覆盖文件及输入长度。正式进程使用任务根的原 AISBench 客户端。[编译缓存封存入口](../../reproduction/20261205/xllm-a3/xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/stage_triton_warmup_seed.py)

| 现象 | 处理和确认 | 依据 |
| --- | --- | --- |
| 旧原生包冷 256K 为 1.57 token/s | 保留为旧引擎结果，#3011 同档继续待测 | [旧正式回执](../../reproduction/20261205/xllm-a3/xllm-cold256-current-formal-qualified.json) |
| #3011 32K 首次长预热遇到约 1.25 GiB Engram 临时申请 | 只限制每段门控为 512 行，保持原投影和图内执行，验证 16 rank 后接续计分 | [故障和分块回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold32-engram-workspace-recovery.json) |
| 重复预热受到 JIT 和 KV 前缀命中影响 | 仅复用 15 个 Triton 对象到新进程，复核冷输入和计时后质量 | [实际比较](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold32-seeded-qualified.json) |
| 冷 64K 正式的 eager MegaMoE 工作区 OOM | 只限制 eager 的单次调用容量，保留 ACLGraph、服务预算和 KV 上限 | [当前候选](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold64-eager-mega-moe-cap-started.json) |

eager 容量候选的[启动入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_eager_mega_moe_tier.sh)要求先准备同一节点的已校验 Triton 种子。该入口由原模型源码生成只读覆盖，在容器内校验覆盖摘要，并在测量范围记录该摘要。[覆盖生成脚本](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/prepare_pr3011_eager_mega_moe.py)

[长档工作区恢复入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_long_headroom.sh)用同一节点的长档种子重新启动，KV 预算从 6 GiB 降至 5.5 GiB。128K 延续已测的 eager 2048 行候选，256K 延续上一个同机原配方。测量范围记录实际缓存上限，冻结负载、图和采样配置沿用。[长档诊断回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold-long-kv-headroom-started.json)

冷 256K 的 MC2 候选通过[rank 启动覆盖生成脚本](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/prepare_pr3011_mc2_rank_launcher.py)仅把 MegaMoE 开关设为关闭，保留原 fused MC2、6 GiB KV 预算和冻结负载。在双进程入口执行前，设置 `TASK18_XLLM_PR3011_MC2_LAUNCHER` 为阶段中的生成文件。编译预热与正式均加载同一覆盖，编译种子记录该启动脚本摘要。[长档排查回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold-long-headroom-outcome-mc2-started.json)

MC2 正式失败定位到 eager `DispatchFFNCombine`。新的[512 行复测入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_mc2_tiled_tier.sh)复用此前同节点 MC2 编译文件，在已保留 rank 对齐的 dispatch 路径中减小每次调用的行数。Decode 图、6 GiB KV 上限和冻结负载保持。[eager 覆盖生成](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/prepare_pr3011_mc2_prefill_tiles.py) · [失败与复测回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold256-mc2-eager-512-recovery.json)

512 行 MC2 通过下一轮稳态预热，正式失败发生在 FFN 的 `hc_post`。新候选用同一原生算子分 512 行处理，将各行写回本层 attention epilogue 产生的独占 BF16 残差。该实现只在 NPU eager FFN 启用。候选入口顺序接收任务根、新阶段、上次失败阶段、已验编译种子阶段、模型、两套设备锁和 Engram 覆盖。新阶段包含入口、生成脚本、上次 rank 启动器、原 AISBench 脚本及这些文件的 `inputs.sha256`。启动后核对容器内模型覆盖摘要，正式整轮和固定答案待收。 [启动入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_mc2_hc_tier.sh) · [覆盖生成](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/prepare_pr3011_hc_post_reuse.py) · [恢复回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold256-mc2-hc-post-recovery.json)

出现新的 OOM、编译干扰或输入身份不符时保留最近一次结果目录，在有授权的计算卡上以干净进程复测。门控覆盖由环境变量选择，移除该变量可恢复原包源码。相对指针里的内部机时、缓存或许可来源需要按相同环境重新准备。

FFN 残差复用候选通过稳态预热，正式在 MC2 派发申请 738 MiB 时失败。复测时将该失败阶段作为 [mHC 入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_mc2_hc_tier.sh) 的第九个参数，并在新阶段放入 [MC2 覆盖生成脚本](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/prepare_pr3011_mc2_prefill_tiles.py)。只将 eager 派发上限由 512 调为 256，per-rank 接收行数上界由 49152 降至 24576。真实峰值和正式吞吐待测。 [失败和复测回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold256-mc2-256-row-recovery.json)

256 行 MC2 的正式失败移到尾段回放 KV 准备。将该失败阶段作为同一入口的第十个参数，启动器会在固定源码中把回放 eager `hc_pre` 限制为 512 行一段，分段仍执行原算式。图内和小批继续走原调用。7 个行数、设备和图的夹具通过，真机候选进入冷 256K 预热。 [回放失败与重启](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold256-replay-hc-pre-recovery.json)

[128K 接续入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_128_after_256.sh)先核对 256K 同一候选的正式窗口与固定答案，待其退出并释放整机后，以相同 MC2 和回放配置执行冷 128K。接续阶段用独立目录保存父回执哈希和客户端记录。

MC2 冷 256K 正式取得 4 条满长后按时间上界中止。SQLite 部分回执使用单调时钟，复算按保留的启动锚点换算为墙钟。切换到原生 MegaMoE，保留两处 mHC 修复，eager 单次调用上限 512 行。冷 128K 的 512 行候选在 vendor 工作区申请 1000 MiB 时退出，256 行候选复用该几何和原 KV 预算，在同节点其他正式工作结束后接续。 [部分窗口与两档记录](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold256-mc2-retirement-mega-replacement.json) · [同机入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_bounded_mega_tier.sh)

128K 和 256K 的首次正式均完成 32 条满长和零前缀计数检查。分别产生 6 和 8 个新 NPU 二进制，集中在两类 SWA 内核，按计分程序保留窗口并复跑。复算入口对原始详情和 SQLite 检查长度、C16、计时边界和摘要，同时保留编译活动标记。 [诊断结果](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold128-cold256-formal-compile-affected.json) · [复算入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/audit_compile_flagged_formal.py)

新版 #3011 的调度文件与已验 [独占 Decode 补丁](../../reproduction/20261205/xllm-a3/xllm-colocated-dp-budget/decode-after-prefill/prefill-first-decode-opportunity.patch) 的输入摘要一致。把补丁应用到私有源码副本并按 [CPU 夹具](../../reproduction/20261205/xllm-a3/xllm-colocated-dp-budget/decode-after-prefill/check_xllm_decode_after_prefill.cpp) 分别验证开关。准备构建目录时，放入修改后的 `prefill_first_policy.cpp`、[原构建助手](../../reproduction/20261205/xllm-a3/xllm-colocated-dp-budget/build_xllm_scheduler_overlay.py)、[链接助手](../../reproduction/20261205/xllm-a3/xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/link_grouped_qli.py)、本节两个脚本及校验清单。CPU 容器复用已封存编译目录，仅更换 scheduler 归档中的一个对象。

基线重链接的库依赖与动态符号接口一致，完整 ELF 摘要发生变化。同机策略归因须使用同一个新引擎，只切换独占 Decode 开关。长档接续入口先等待当前正式进程释放整机，校验构建回执，再对实际容器中的程序摘要和开关做回读。 [构建回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/pr3011-decode-opportunity-build-qualified.json) · [无设备构建](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/build_pr3011_decode_opportunity.sh) · [链接脚本](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/relink_pr3011_decode_opportunity.py) · [正式接续](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_decode_after_parent.sh)

两类 SWA 内核将页表宽度和行跨度作为运行时参数，保留窗口、页尺寸和单次操作的切片关系。单卡夹具覆盖 5 种页表宽度、非紧密行跨度和两种验证宽度。SWA 打包 5 例和私有页元数据 10 例均与 CPU 参考逐值一致，设备二进制数分别从 5 降到 1、从 10 降到 2。 [生成入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/prepare_swa_runtime_table.py) · [设备入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_swa_runtime_table_probe.sh) · [设备回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/swa-runtime-table-device-and-fresh-128k.json)

正式复测用新进程，避免同进程自动重试带入前缀命中。接续入口只从已结束的同版本运行封存 Triton 编译文件，重定向其中的对象路径，并核对容器实际导入的两个新模块。当前实见 399 个文件和 76 个编译组。端到端吞吐和固定答案待测。 [编译文件封存](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/seal_completed_triton_cache.py) · [冷重启入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_fresh_swa128.sh)

独占 Decode 候选的冷 256K 完成 16 条预热和 32 条正式，独立 SQLite 计分 318.4656 秒、102.8934 token/s。同节点四提案 vLLM 为 72.8107 token/s。平均/P99 TTFT 为 49.0362/102.1589 秒，TPOT 为 101.9/202.3 ms/token。固定答案 16/16，短正控 2/2。实际读回新引擎摘要、开关值和策略触发日志。策略归因使用同一二进制和模型覆盖的关闭对照。 [正式回执](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/cold256-decode-opportunity-qualified.json) · [关闭对照入口](../../reproduction/20261205/xllm-a3/xllm-pr3011-native/run_pr3011_decode_control_after_trial.sh)
