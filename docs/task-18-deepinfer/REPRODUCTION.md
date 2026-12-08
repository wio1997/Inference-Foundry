# DeepInfer PR #285 昇腾 910C 复现入口

本次在 ARM64 的 910C 单机上使用 DeepSeek-V4.1-Flash-1017 W8A8，8 张物理卡映射为 16 个逻辑设备。DP4、CP4、EP16，4 个 DSpark 提案。深度推理程序取 `61eaf4058d5aae1ba61eb725dded86b8117fdc8e`，vLLM Ascend 算子提供程序取 `e0e8dc91ce5a5a03f5cd18176bc6f4ec5fd0e4a8`。CANN 9.2.1 镜像 Docker image ID 为 `sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c`。[PR #285](https://github.com/deepseek-ai/DeepInfer/pull/285) · [原件清单](../../reproduction/20261208/deepinfer-a3/deepinfer-pr285-native-source-stage.json)

## 准备运行时

`TASK_ROOT` 为当前节点的可写任务根，模型目录、目标驱动和已签封运行包由执行环境提供。使用分支的 [provider 准备脚本](../../reproduction/20261208/deepinfer-a3/stage_deepinfer_pr285_provider.sh)、[provider 构建记录](../../reproduction/20261208/deepinfer-a3/build_deepinfer_pr285_native_provider.sh) 和 [主机运行包准备](../../reproduction/20261208/deepinfer-a3/prepare_deepinfer_pr285_host_runtime.sh) 对照原来的准备过程。历史构建脚本含旧任务的完成回执和构建缓存依赖，复用时先核对依赖和已存在的材料。设备 ABI 和实际软件依赖以 [原生 ABI 回执](../../reproduction/20261208/deepinfer-a3/deepinfer-pr285-provider-a3-device-abi.json) 及 [Python 依赖](../../reproduction/20261208/deepinfer-a3/deepinfer-pr285-python-wheels.tsv) 为准。

使用 [冷负载 Packed 服务入口](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/run_deepinfer_pr285_single.sh) 前，运行根应包含经过验证的 DeepInfer `deepinfer-pr285`、模型校验、编译好的 host runtime、FlashMLA、Python 依赖、provider、AISBench 客户端工具和冻结输入。在 Linux 上使用 Bash。启动脚本会复查实际 provider、运行时根、资源状态并进入正式或质量入口。模型权重由调用者提供。

## 已准备运行包的首档调用

`MODEL` 是运行权重目录，`POOL` 和 `LEGACY` 指向既有设备锁。`PACKED_DIR` 是经过 `packed-overlay.sha256` 校验的服务目录，含启动器、Packed Prefill 覆盖和必要脚本。把本分支对应实现放到该目录后，从当前空闲的整机运行。

```bash
export TASK18_DEEPINFER_TASK_ROOT="$TASK_ROOT"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_LEGACY_NPU_LOCK_DIR="$LEGACY"
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$PACKED_DIR"
export TASK18_DEEPINFER_RETRY_PROFILES=32768
bash "$PACKED_DIR/run_deepinfer_pr285_single.sh" "$MODEL" "$POOL" formal
```

压测使用冷 32K、64K、128K、256K，输出 1024、并发 16、16 条预热和 32 条正式。受影响的稳态阶段单独注明。计分以临时服务运行记录中的正式 JSONL 和 SQLite 为准，检查真实请求长度、全部输出长度、并发、编译活动和设备归属。跨机的参考仅作历史参考。使用相同入口的 `quality` 模式跑生成正确性；固定答案测试结果独立于计时。

## 调优路线和取舍

| 方向 | 处理和决定 | 回执 |
| --- | --- | --- |
| 前向输入、启动内存 | Wv 及 MoE 布局在 CPU 侧准备，避免 NPU 装载峰值；真实图、短输出及正式可复现入口已有材料 | [启动布局](../../reproduction/20261208/deepinfer-a3/deepinfer-pr285-a3-moe-layout-receipt.json) |
| Packed Prefill 几何 | 64K 并行读取与一次性页表准备的候选提高同机吞吐；128K 同一几何回退 | [64K](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-prefill-geometry/packed-geometry-64k-pair-qualified.json) · [128K](../../reproduction/20261208/deepinfer-a3/deepinfer-packed-service/packed-prefill-geometry/packed-geometry-128k-pair-qualified.json) |
| Engram NUMA | 真机 INT8 权重和 FP32 缩放均匀注册，冷 64K 整模没有建立可重复增益 | [机制](../../reproduction/20261208/deepinfer-a3/deepinfer-engram-numa/int8-two-rank-qualified.json) · [整模正式窗口](../../reproduction/20261208/deepinfer-a3/deepinfer-engram-numa/cold64-model-formal-observed.json) |
| W8A8 路由 | EP16 真实设备、合成专家权重，统一 padding 后逐值一致，局部设备图耗时低 2.71% | [混合行数](../../reproduction/20261208/deepinfer-a3/deepinfer-w8-mega-moe/route-probe-ep16-mixed-qualified.json) |

保持原候选数据和服务护栏。发生 OOM、取卡失败或测量窗口编译时保留原件，再从项目已有锁入口恢复。已接受的配置和设备探针不互相外推。

需要分辨 Prefill、Decode 的真实设备时间时，使用[定点诊断入口](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_deepinfer_phase_window.sh)。它从冻结冷 128K 输入发送 16 条诊断请求，每条输出 128 token，在一个 driver 采一个实际 Prefill 和一个 Decode step。探针显式同步 NPU，窗口仅用于归因。启用条件和当前状态见[预检](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/trace-preflight.json)。

采集成功后，将实际运行目录的 `phase-windows` 传给[复算脚本](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/summarize_phase_windows.py)。脚本检查 CPU marker、逻辑设备及任务唯一性，并按设备时间并集合并重叠区间。[已完成采集](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/phase-capture-complete.json) · [可复核结果](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/phase-attribution.json)

同一目录也可用于[原始任务名称绑定](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/bind_unnamed_device_tasks.py)。页调度候选使用[单卡入口](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_conservative_schedule_probe.sh)复验，再通过[冷 128K 整模入口](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_deepinfer_metadata_candidate.sh)接续同机冷负载。[候选源码生成](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/prepare_conservative_packed_schedule.py) · [单卡回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/conservative-packed-schedule-device.json)

首轮若在预热发生编译且正式窗口完成，使用[同机编译文件复验入口](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_deepinfer_metadata_seeded.sh)。按顺序传入任务根、新阶段目录、前一候选阶段目录、模型路径、设备锁和兼容锁。复验仅复制已验证同源运行的 Triton 文件，在合格正式结束后提交 128K 固定答案。[首轮快照](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/cold128-packed-schedule-formal-observed.json)

迁移到另一授权节点后，使用[质量入口](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_relocated_metadata_quality.sh)核对同一候选的 128K 固定答案。先准备归档的 ARM64 运行包、六项模型控制摘要及质量客户端。入口重定位并校验 provider 和 W8A8 布局文件，构建完整的私有源目录再只读挂载。质量结果记录实际节点，与原同机性能数字分别核查。[运行包重定位](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/prepare_relocated_metadata_quality.py) · [迁移回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/cold128-packed-schedule-seeded-formal.json)

迁移后的同节点四提案 vLLM 参考已完成冷 128K，16 条预热及 32 条正式均为冻结输入、1024 输出、零编译。独立 SQLite 复算 137.4408 token/s，平均和 P99 TTFT 为 35.8878、74.6749 秒，TPOT 为 73.3、142.7 ms/token。该条仅记录参考组，DeepInfer 同机正式仍待核对。[参考预检](../../reproduction/20261208/deepinfer-a3/vllm-same-host-reference/cold128-replacement-host-reference-preflight.json) · [正式回执](../../reproduction/20261208/deepinfer-a3/vllm-same-host-reference/cold128-replacement-host-reference-qualified.json)

同机 DeepInfer 候选使用[正式接续入口](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_deepinfer_retained_metadata_formal.sh)。入口等待本节点 vLLM 成功结束，核对其冻结输入摘要，再从已完成固定答案的同源运行复制 Triton 定址缓存。预检和编译缓存准备分别见[正式准备](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/prepare_retained_metadata_formal.py)和[缓存复制](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/seed_retained_metadata_quality.py)。

该同机冷 128K DeepInfer 正式窗口独立复算 73.7018 token/s，32 条满长且零编译。16 条预热均满长，期间有 104 个编译产物变化，整轮按现行口径排除。与同机 vLLM 的 137.4408 token/s 相比，正式窗口观测低 46.38%。保持首 token 后的平均 138.204 秒时，即使将首 token 等待压为零，C16 的条件容量上限仍为 118.55 token/s。长档需要同时缩短流式阶段的等待。 [诊断回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/cold128-retained-host-formal-window.json)

[压缩 CA 读取诊断](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_physical_ca_prefill_probe.sh)在正式进程结束后取一张物理卡。对照继续组装 BF16，实验沿原页表读取物理压缩 CA，SWA 继续用 BF16，两段输出按 FP32 LSE 归并。夹具覆盖空 CA、右端掩码、非顺序物理页和被选中的零填充行。计时包括映射应用、两段注意力与归并，静态物理映射初始化在计时前。局部设备结果用于决定是否接入整模。 [设备探针](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/probe_physical_ca_prefill.py)

物理零行、归一化补偿及 Triton 归并三组共 14 个设备用例均满足误差阈值。融合归并的 2048 行中位耗时为 FP8 32.00→26.81 ms、FP4 35.86→29.12 ms，8192 行则都慢于组装 BF16 的对照。原 CP4 整模 Profile 捕获到每 rank 2048 个查询行。生产接入时可先限定实际 2048 行以内的稀疏压缩路径，再核对冻结输入、固定答案、混跑墙时和 HBM 峰值。 [单卡设备回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/physical-ca-prefill-device-qualified.json) · [归并实现](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/merge_physical_ca.py)

整模候选在保留节点复用同一冷 128K 对照的模型、CPU 权重布局、C16 和四提案，稀疏倍率 2、512 个 CA 索引、局部行数不超过 2048 时使用物理 CA。SWA 保持 BF16，前缀可见性、CA 零行的分母贡献和同源层的 SWA 缓冲区得到保留。段表映射由设备生成，并在本次 Prefill 的元数据中复用。正式窗口结束后提交同档固定答案。 [模型入口](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_physical_ca_candidate.sh) · [接入准备](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/prepare_physical_ca_model.py) · [启动回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/physical-ca-model-started.json)

物理 CA 整模 128K 正式为 59.8147 token/s，预热和正式均零编译，固定答案 16/16。正式日志记录 2048 查询行和 53248、57344 个逻辑 CA token。此前同机稳态正式窗口 73.7018 token/s，候选低 18.84%，等待首 token 与流式输出并存的时段从 359.99 增至 458.33 秒。原 BF16 组装方案保留。实见规模的单卡三路测试中，现有分拆路径仍快于 BF16 组装，也快于再切换到原生 SWA 的路径。 [整模回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/cold128-physical-ca-formal-qualified.json) · [大上下文单卡对照](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/physical-ca-large-context-swa-probe.json)

当前在原 BF16 组装配方上单独试验 YoCo compact，尾段保留 140 token。该候选保留四提案、冷 128K 和原模型，暂按诊断口径测量，计时后执行长上下文固定答案。 [尾段诊断入口](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/run_packed_yoco_140.sh)

YoCo 140 的冷 128K 正式窗口为 23.7309 token/s，32 条均满长，正式无编译，预热有 160 个编译产物变化。TTFT 平均/P99 为 240.1684/471.1166 秒，TPOT 为 434.9/1028.8 ms/token。相对同节点原配方的正式窗口 73.7018 token/s，当前变化为 −67.80%。固定答案 16/16，短正控 2/2。吞吐候选保留原 BF16 组装方案。 [诊断回执](../../reproduction/20261208/deepinfer-a3/deepinfer-critical-path/cold128-packed-yoco140-formal-window.json)
