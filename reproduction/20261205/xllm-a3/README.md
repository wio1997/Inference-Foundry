# xLLM A3 DeepSeek-V4.1-Flash-1017 准备记录

已核对 A3 镜像、源码版本和 Eco-Tech 1017 W8A8 权重控制文件。新版 xLLM 已在 910C 上启动，16 个 rank 均因 V4.1 的分组 KV 限制拒绝四提案 DSpark。下文的计分记录注明实际使用的镜像和源码。

| 项目 | 核对结果 |
| --- | --- |
| xLLM 源码 | `fab460acf3da28b552b17f31a5f52cb088c4e8c6`。3911 个非子模块文件与 Git tree 的 blob 一致。V4.1 NPU 基础适配来自上游 [PR #2734](https://github.com/xLLM-AI/xllm/pull/2734)。 |
| 昇腾开发镜像 | `quay.io/jd_xllm/xllm-ai:xllm-dev-cann9.1.0-a3-openeuler24.03-py3.12`，2026-11-26 发布，arm64，固定摘要 `sha256:e6acda96cbd9db9e7d7100223686513435f175af3f737ab30a9894f84e46641b`。[Quay 标签清单](https://quay.io/api/v1/repository/jd_xllm/xllm-ai/tag/?limit=100&onlyActiveTags=true) |
| 权重 | `Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8`，六份控制文件符合 [单机指纹](../../20261128/model-control-hashes.json)，索引引用的 142 份分片在位。核对范围见 [准备快照](preflight.json)。 |

官方 A3 开发标签 `quay.io/xllm-ai/xllm:latest-a3-arm64` 在 2026-12-06 核对时指向新摘要 `sha256:44f3ca5ed6fddc5c970b4866179095dd646ab4fe875fe4935696ea3c6a7f2f22`。该镜像为 Linux ARM64、CANN 9.3.0，源码包含 V4.1 Flash 基础适配。截至 08:56 UTC+08:00 再次核对，Quay 标签仍指向这一摘要。W8A8/DSpark [PR #2844](https://github.com/xLLM-AI/xllm/pull/2844) 已关闭且未合入。新版 CANN 9.3 构建已用于 910C 整模启动，四提案启动和零提案生成的状态见下文。已取得的正式数字对应上表 CANN 9.1.0 开发镜像、固定 PR #2844 源码和本项目适配。[新摘要回执](xllm-a3-official-image-tag-refresh-20261206.json) [原镜像回执](xllm-a3-official-image-registry.json)

备用 910C 的 16 个逻辑设备已通过主备锁与空闲 HBM 检查，已导入固定镜像并复核同一引擎和模型索引引用的 142 个分片。首次启动保留四提案，16 个 rank 的 `Options::validate` 均在分组 KV 的推测解码检查退出。第二次仅在短生成入口关闭草稿，16 个 rank 进入权重加载后因缺少 Engram tokenizer 哈希文件退出。正式压测沿用原四提案条件，生成与四档成绩待验证。 [首次启动回执](xllm-a3-current-real-launch-receipt.json) · [镜像与引擎中继](stage_xllm_a3_current_smoke_peer.sh) · [验证入口](run_xllm_cann93_bench.sh)

Engram 哈希文件由当前引擎的 `build_engram_hash_state` 在 CPU 容器生成。串行 tokenizer 路径已输出 129280→99092 的 token 映射和 2×4 乘数，权重目录以只读方式挂载。诊断入口用 `TASK18_XLLM_ENGRAM_HASH_STATE` 指定任务目录内的文件，模型视图核对 config、tokenizer 和生成文件摘要再建立链接。更换 tokenizer 的 CPU 夹具已验证拒绝行为。首次挂载该修复的尝试未获得整机设备锁，已交由资源队列在设备可用时重试。 [生成和诊断回执](xllm-a3-current-engram-hash-state-receipt.json) · [生成脚本](prepare_xllm_engram_hash_state.py) · [模型视图](prepare_xllm_context.py) · [资源队列](queue_xllm_a3_engram_smoke.sh)

后续带 Engram 文件的 910C 启动进入投影权重加载。16 个 rank 均在主模型首层请求缺失的 `wq_a.weight_scale`。1017 的描述文件声明 40 层主模型和 3 层草稿的 `wq_a`、`wkv` 为浮点，`wq_b` 为动态 INT8。代表层的 safetensors header 显示 BF16、BF16、I8。补丁按每个投影的描述选择权重类型，零提案诊断可以用 `TASK18_XLLM_PROJECTION_OVERLAY` 单独挂载这份模型代码。 [权重描述和头部核对](xllm-a3-v41-projection-contract.json) · [混合精度投影补丁](xllm-v41-mixed-projections.patch)

旧 PR #2844 的 V4.1 DSpark 草稿模型已移植到独立候选，包含 Python 注册、C++ 草稿参数和只使用滑窗的草稿模型构造。固定 A3 镜像内的 CPU/meta 探针用真实 1017 描述核对主模型首尾与索引投影、草稿 3 层及每 token 从 128 个专家选 3 个。探针模拟平台选择，四提案服务仍需原生窗口所有权、验证步和提交回退逻辑。原生投机校验保留。 [草稿构造补丁](xllm-v41-dspark-draft-construction.patch) · [CPU 验证回执](xllm-a3-v41-projection-and-draft-cpu.json) · [CPU 探针](probe_xllm_v41_projection_and_draft.py)

草稿缓存分支沿用 V4.1 的形状、显存估算、分区和存储路径。主模型包含 C1/C2 时，投机分配保留原目标分组容量和共同块号。六个相关翻译单元已用固定 Arm64/CANN 镜像和原编译数据库通过语法检查。下一阶段仍需验证请求私有窗口、接受长度和回退状态。 [分组缓存补丁](xllm-v41-draft-grouped-cache-layout.patch) · [编译回执](xllm-v41-draft-grouped-cache-native-syntax.json) · [检查脚本](check_xllm_v41_draft_native_sources.py)

新候选给 V4.1 DSpark 草稿选择 CSA2 后端。构造草稿输入时，只传入目标块表的首个 SWA 池，目标输入继续使用 SWA、C1 和 C2。固定镜像的 CPU 对照用 1017 配置核对了三层草稿的跨块槽位和目标分组，同时验证进入第 37、38、39 层的残差按配置次序拼接，草稿输出归一化只执行一次。残差值使用 CPU 夹具层验证。 [注意力后端和块表补丁](xllm-v41-draft-attention-backend.patch) · [残差补丁](xllm-v41-draft-hidden-state.patch) · [Arm64 CPU 与 C++ 语法回执](xllm-v41-draft-attention-cpu-receipt.json)

五行 SWA 的 CPU 对照使用实际 CSA2 张量路径。按请求保留五行时与逐 token 提交一致。提前扩展为五条序列时，后四行会读取尚未写入的历史槽。候选在验证时保留 V4.1 请求组，叠加两处 DFlash 修改后已通过固定 Arm64/CANN 编译数据库的语法检查。仍需设备验证压缩状态、拒绝回退与 ACLGraph，原四提案启动保护继续生效。 [按请求验证补丁](xllm-v41-draft-verify-request-blocks.patch) · [SWA 对照入口](probe_xllm_v41_verify_swa.py)

实测 eager CSA2 CPU 张量路径。覆盖 C1 与 C2、6 个跨滑窗前缀及五行验证后接受 1 到 5 行，共 60 组。恢复生成的最大绝对差为 1.1921e-7，可见索引、Key、SWA 及 C2 半组状态逐值一致。压缩投影与输入用固定夹具，调度器、接受采样和 ACLGraph 未覆盖。 [C1/C2 探针](probe_xllm_v41_verify_compressed_rollback.py) · [CPU 回执](xllm-v41-c1c2-rollback-cpu-receipt.json)

固定版 ACLGraph 的准入检查要求每个 token 对应一行元数据。用五行输入和一行请求块表在 CPU 重现拒绝。独立候选的四提案实机诊断仅允许单机共置的 Python/Ascend 入口、eager 和 auto 索引，必须显式设置 `XLLM_V41_DSPARK_EAGER_TRIAL=1`。启动校验已通过 Arm64/CANN 语法检查。隔离构建初次缺 TorchNPU 头文件别名，其后已在构建容器补回。图路径和完整真机验证仍待完成。 [准入探针](probe_xllm_v41_verify_acl_layout.py) · [诊断补丁](draft-eager-trial-admission.patch) · [构建脚本](build_xllm_v41_eager_candidate.sh) · [准入和语法回执](xllm-v41-acl-layout-and-eager-admission.json)

独立 eager 候选于 10:05:42 完成原生链接和 CPU 入口检查。随后独立图候选把每个请求的五行验证输入和每组 KV 块表分开保存。固定镜像的 CPU 夹具覆盖四个 DP rank、空闲 rank、混合批拒绝以及原地刷新槽位。图形状的 60 组 C1/C2 回退对照通过，最大绝对差为 1.1921e-7。图候选于 10:15:34 原生链接和 CPU 入口检查通过。两份引擎在试验节点按 eager、ACL 的顺序等待真实短生成。ACL 入口通过请求绑定的四提案计数和 16 个 rank 的目标图重放记录验收。 [eager 构建回执](xllm-v41-eager-native-build.json) · [图布局补丁](draft-csa2-acl-request-layout.patch) · [图诊断准入](draft-csa2-acl-trial-admission.patch) · [CPU 布局探针](probe_xllm_v41_grouped_acl_metadata.py) · [图构建回执](xllm-v41-grouped-acl-cpu-layout.json)

挂载混合投影补丁后，16 个 rank 越过原权重 scale 失败点，随后在 MoE INT8 权重布局转换报 `cce.product_init` 缺失。单卡对照中，仅用 CANN 时转换逐值一致。先导入 TileLang 会复现 CANN 错误，先执行 CANN 转换则在导入 TileLang 时缺失 TVM 类型符号。固定镜像内两套 TVM 使用相同 SONAME，文件摘要不同。 [三组设备对照](xllm-a3-cann-tilelang-linkage.json) · [顺序探针](probe_xllm_cann_tilelang_order.py)

CPU 上把 TileLang 的 TVM 依赖改为独立 ELF 名称后，在先加载 CANN TVM 的条件下，使用局部符号绑定已经能加载 TileLang 动态库。带 `RTLD_DEEPBIND` 的对照在分配器处退出。Python TVM 模块隔离、同进程设备算子和整模生成仍待验证。 [ELF 复现脚本](probe_xllm_tilelang_tvm_linkage.py)

后续在固定镜像验证了官方文档中的 `ACL_OP_INIT_MODE=1`。同一映射设备的默认配置和该开关均在导入 TileLang 后复现 `cce.product_init`。在镜像副本中同时隔离 ELF 名称、Python TVM 名称和 Cython 导入后，先 CANN 的顺序逐值通过格式转换、256 元素 TileLang 向量加法以及再次转换，退出码为 135。关闭预加载并启用 DEEPBIND 后，CPU 导入退出 0，两个设备变体仍报分配器错误。当前私有 TVM 方案只作为诊断。 [顺序与退出回执](xllm-a3-tilelang-python-isolation-receipt.json) · [私有包构造](prepare_xllm_tilelang_isolation.py) · [同进程设备探针](probe_xllm_cann_tilelang_coexist.py) · [单卡运行入口](run_xllm_cann_init_mode_probe.sh)

已拦截当前 xLLM 原生初始化首次导入 TileLang 的调用栈，入口为可选 KV 索引适配器 `xllm_kernel.ops.kv_cache.tilelang`。用 `XLLM_PREPARE_OPTIONAL_TILELANG=0` 跳过启动器中可选的四个 TileLang 适配器后，单卡原生初始化通过。V4.1 的稀疏注意力、量化索引、超连接和 MoE 路由绑定均在位。CANN INT8 格式转换逐值一致，进程正常退出，默认选择保持原有行为。整机零提案短生成使用同一投影和 Engram 修复，等待资源。 [导入和格式探针](probe_xllm_tilelang_startup_import.py) · [可选适配器诊断补丁](xllm-optional-tilelang-init.patch) · [整机验证入口](run_xllm_cann93_bench.sh)

零提案启动保留全部 8 个 Engram 共享分片，仅 4 个 rank 完成权重加载。首层的 4 把文件锁仍由已关闭分片文件描述符的加载进程持有。原生 Arm64 `MAP_SHARED` 夹具复现了映射存续时的持锁行为，加入显式解锁后第二次打开可立即取锁。修复在写入和就绪标记发布之后释放锁，异常路径也释放。08:54 重跑后 16 个 rank 均确认模型初始化成功。接下来的 KV 缓存分配因分组布局缺少 INT8 索引 scale 而在 16 个 rank 退出。已为当前零提案诊断增加 `TASK18_XLLM_SMOKE_AUTO_INDEXER=1`，让索引使用镜像默认的模型 dtype。四组各 16 个模拟 rank 命令已核对，正式入口仍传入 INT8。下一次零提案实机诊断等待整机。 [源码补丁](xllm-v41-engram-mmap-lock.patch) · [Arm64 探针](probe_xllm_engram_mmap_lock.py) · [验证与重启回执](xllm-a3-engram-mmap-lock-receipt.json)

09:22 启动的零提案复验用镜像默认索引缓存，在原 6 GiB KV 预算下完成 16 个 rank 的模型和分组缓存初始化。4 个 rank 随后在 CSA2 可见性索引申请 8.03 GiB 时退出。候选沿用原 256 行分块计算，仅将可见性索引与掩码构造移入同一分块。固定 Arm64 镜像的 CPU 对照覆盖 1、256、257、513 行及 SWA、C1、C2，12 组输出逐值一致，掩码最大 256 行。已排队在同样的镜像、权重和零提案设置下复验。 [分块补丁](xllm-v41-csa2-query-tile.patch) · [CPU 探针](probe_xllm_csa2_query_tile.py) · [实际失败和候选回执](xllm-a3-csa2-query-tile-receipt.json)

09:35 启动的分块版在全部 16 个 rank 通过模型和 KV 初始化，日志中未复现原可见性索引失败。启动预热随后在 HCCL 异步栈报告 1074790400 字节的设备内存分配失败。09:45 开始的零提案复验保留图启用与原 6 GiB KV 设置，通过 `TASK18_XLLM_SMOKE_LAZY_GRAPH=1` 将启动图预热延迟到真请求。两组零提案设置和正式设置的 48 个模拟 rank 参数均核对。 [真机启动和重试回执](xllm-a3-csa2-tiled-device-startup.json)

09:45 启动的零提案实例于 09:50:36 通过整机短生成。固定镜像和 Eco-Tech 1017 W8A8 权重完成 16 rank 模型初始化和分组 KV 初始化。实际请求收到 11 个输入 token 和 16 个生成 token，文本非空，启动脚本退出 0。四提案诊断队列依赖独立原生构建，按实际请求统计核验每个验证轮提出 4 个 token。保留图执行和正式四档仍待真机验收。 [16-token 回执](xllm-a3-v41-zero-draft-generation.json) · [四提案诊断队列](queue_xllm_v41_eager_trial.sh)

xLLM 选中键 CSA2 候选在单卡 512 query 行、16 heads、C2 的合成对照中，130560 token 前缀从 174.1765 ms 降为 37.42 ms。32768 token 前缀从 11.445 ms 升为 36.8125 ms。独立候选只对至少 65536 个压缩 key 且至少 32 行 query 的 eager Prefill 开启。ACL 验证和普通 Decode 继续使用参考路径。原 ACL 验证结束后，使用冻结 256K 输入和 16 输出核对该路径的实际触发。 [设备回执](xllm-csa2-selected-prefill-device-receipt.json) · [带门槛补丁](xllm-csa2-selected-key-prefill-only.patch)

1017 checkpoint 的两层 Engram 表使用 I8 代码和 group32 的 F8_E8M0 scale。固定版本的 xLLM 读取层将 F8_E8M0 暴露为 uint8，昇腾 Python loader 要求 FP32 scale，并把 Engram 表切片放到模型设备。这个差异会影响权重加载和 TP4×DP4 的显存预算。

[适配补丁](deepseek-v41-a3-engram-uva.patch) 保留 xLLM 原有 TP 行归属及 TP all-gather。候选把每层每个 TP rank 的切片放入容器私有 tmpfs，由同机 DP replicas 共用。UVA 查表沿用 [Foundry A3 INT8/E8M0 实现](../../../compat/runtime/g30/engram_npu_uva.py)，以原始 code 和 scale 字节查表。启用方式为给 `XLLM_V41_ENGRAM_SHM_DIR` 指定本次服务独占的私有 tmpfs 目录。[A3 数值与图重放探针](check_engram_uva.py) 用 17 行 × 256 的确定性数据在单个逻辑设备上验证了 eager、越界行和改写静态输入后的 ACLGraph replay。完整 Engram 表、多 rank 共享加载和整模生成-推理路径仍待验证。[探针与输入核对回执](verified-inputs-and-probe.json)

计分复用四档原始输入与端到端时钟定义，32K、64K、128K、256K 输入，1024 输出，C16。单机每档预热 16 条，计分 32 条。八份文件的 SHA-256 均与参考清单一致，其中 128K 和 256K 正式输入用原始生成规则重建。PD 32K 参考结论合并两批。TP4×DP4、EP16、KV 页与类型、prefill 预算、Engram 和投机配置需要在服务启动后逐项核实。参考版本和配置见 [单机四提案](../../20261128/width4-steady/README.md) 和 [1P1D](../../20261129/1p1d/README.md)。

## 单机四框架目标

在同一 910C、冻结输入和同等启动约束下，xLLM 与 DeepInfer 都须在 32K、64K、128K、256K 各档达到高于 vLLM 0.32.0rc1 的输出 TPS。原版 SGLang 也参与各档比较。融合 SGLang 结合 xLLM、DeepInfer 和 vLLM 的有效机制，各档目标是四个合格单框架最佳吞吐的 1.5 倍。保留 TTFT、TPOT、正确性、请求计数和 1P1D 参考复现。 [完整单机契约](single-node-contract.md) · [vLLM 实测审计](vllm032rc1-single-four-tier-audit.json)

[四档归并脚本](compare_task18_four_tiers.py) 读取 SGLang 审核回执和两个引擎的实际 AISBench 输出。每个纳入档位需通过预热、正式请求、长度、时间及镜像核对。SGLang 回执应先与当前同一主机、模型和冻结输入的原件交叉核对，再在归并时传入 `--same-host-reviewed`。四套成绩齐全且范围匹配的档位才冻结分母和 1.5 倍目标。

07:26 正式计分节点的新版 xLLM 四提案启动已退出。启动器生成 16 份 rank 命令，其中 12 份日志记录相同的分组 KV 投机校验失败。该轮未进入 AISBench。 [正式节点启动回执](xllm-a3-current-real-launch-receipt.json)

### SGLang 双供体融合正式结果

同一 910C 主计分节点、冻结输入、C16、1024 输出，每档预热 16 条并计分 32 条。原配方与融合运行的 192 条客户端时钟均已从实际请求和 SQLite 结果复核。融合版启用 xLLM 独立流 Engram 查表和 DeepInfer FuseEP 路由缓冲区复用。下表显示原配方与融合版的单批次差异。 [融合验收回执](sglang-two-donor-fusion-4tier-audited-receipt.json) · [全指标与区间复算](sglang-two-donor-fusion-4tier-comparison.json)

| 输入 | 原配方 → 融合 TPS | TPS 变化 | 平均 TTFT（ms） | 平均 TPOT（ms/token） |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 346.55 → 360.60 | +4.05% | 6954.8 → 7979.2 | 33.4 → 31.2 |
| 64K | 257.36 → 274.77 | +6.77% | 15215.2 → 15350.4 | 39.9 → 39.6 |
| 128K | 164.61 → 177.63 | +7.91% | 27269.0 → 26035.3 | 62.7 → 57.6 |
| 256K | 101.50 → 93.31 | −8.06% | 55316.5 → 55618.7 | 94.5 → 106.9 |

256K 整批增加 28.31 秒。等待首 token 与流式输出重叠的客户端区间增加 40.35 秒，只有流式输出的区间缩短 12.62 秒。256K P99 TPOT 从 166.4 增至 243.4 ms/token。融合版保留为待消融候选，当前无法归因到某一项改动。正式三框架分母待另外两套同口径成绩。 [时间分区复算入口](compare_sglang_fusion_receipts.py)

下一轮用新建的独立运行目录复用原计分入口。分别设置 `TASK18_SGLANG_DONOR_ABLATION=engram-off` 或 `fuseep-off`，每次只关一个开关并限定 256K。CLI 渲染夹具已核对三个分支，实机消融待测。 [消融入口](run_sglang_two_donor_smoke.sh)

DeepInfer PR #285 在同一主计分节点完成四条短请求，每条返回 16 个 token。固定镜像和内存比例 0.964 已回读。AISBench 计分流程已接续，四档原件待完成。 [主节点短生成回执](deepinfer-pr285-main-short-generation.json)

主计分节点已经安排第一组 256K 消融。原 DeepInfer 计分流程终止后，队列从实测融合目录核对文件摘要并重建独立运行目录，复用冻结输入，只关闭 Engram 预取。队列保留当前运行的整机归属。 [消融队列](queue_sglang_donor_ablation.sh) · [运行目录重建](stage_sglang_two_donor_runtime.py)

DeepInfer 的首个 32K 轮次完成 32 条请求，实际输出 66.4473 token/s。计分期间出现 113 个 Triton 产物变化，其中 14 份为 NPU 二进制，因此该结果留作带编译诊断。当前已安排在原四档与 SGLang 消融结束后，用同节点、同镜像和同权重的编译缓存副本补测受影响档位。补测继续执行预热、输入、输出、时钟及编译活动检查。 [32K 原件索引](deepinfer-pr285-32k-compile-affected.json) · [缓存复制](seed_deepinfer_triton_cache.py) · [补测队列](queue_deepinfer_steady_retest.sh)

DeepInfer 64K 完成 C16 下全部 32 条计分请求，实际输入匹配冻结数据，每条输出 1024 token，SQLite 计时落在 CLI 墙钟内，计分窗口无 Triton 编译产物变化或日志标记。输出吞吐为 43.5119 token/s，平均及 P99 TTFT 为 112.9038、222.2230 秒，平均及 P99 TPOT 为 253.5、542.2 ms/token。单轮结果覆盖当前配置。 [64K 稳态回执](deepinfer-pr285-formal-64k-qualified.json)

DeepInfer 128K 同样完成 32 条冻结输入、C16、每条 1024 输出的正式请求，计分期间无编译产物变化或日志标记。输出吞吐 30.2345 token/s。平均及 P99 TTFT 为 191.2628、383.3187 秒，平均及 P99 TPOT 为 331.6、656.9 ms/token。 [128K 稳态回执](deepinfer-pr285-formal-128k-qualified.json)

DeepInfer 256K 的 16 条预热通过。正式客户端到达 1200 秒时限并退出 124，保留 11 条实际 262144 输入、1024 输出的成功中间记录。32K 编译影响和 256K 超时已纳入同机补测，客户端每阶段允许 5400 秒。两档仍执行输入、时钟及编译稳态检查，并在 SGLang 消融后接续。 [原轮超时证据](deepinfer-pr285-256k-phase-timeout.json) · [补测入口](queue_deepinfer_steady_retest.sh)

历史分支 `deepinfer-dsv41-910c` 确认 10 月 30 日同机两轮 DeepInfer 为 608.90、605.91 token/s，分别比当时 vLLM 高 31.6%、15.4%。历史测试为 32K、C8、DP2×TP8、约 90% KV 命中。当前 C16 冷前缀的 DeepInfer 32K 编译稳态补测完成 32/32，输出 68.1311 token/s，平均及 P99 TTFT 64.1818、125.5922 秒，平均及 P99 TPOT 162.5、287.7 ms/token。同档 vLLM 冷前缀实测为 369.0704 token/s。 [历史来源与当前冷测差距](deepinfer-historical-win-current-cold-gap.json) · [32K 稳态回执](deepinfer-pr285-formal-32k-qualified.json)

当前 DeepInfer A3 Prefill 使用拆分的 Triton QK/PV。将历史分页 BF16 SparseFlashMla 绑定应用于当前显式索引，在 512 行的独立 FP32 抽查发现显著输出偏差。BF16 概率高低位双点积通过数值检查，512 和 2048 行耗时均增加。只归一化一次的 Triton 候选复用原 score 缓冲并保留 FP32 PV，在单卡 512 和 2048 行减少约 38.7% 和 36.5% 的算子耗时。冻结 32K C16 的正式对照结果和阶段耗时见本节后文。 [原生核拒绝证据](deepinfer-pr285-native-prefill-device-rejection.json) · [双点积设备对照](deepinfer-pr285-prefill-pv-hilo-device.json) · [单次归一化设备回执](deepinfer-pr285-prefill-pv-normalize-once-device.json) · [单次归一化补丁](deepinfer-prefill-pv-normalize-once.patch) · [冷测队列](queue_deepinfer_prefill_candidate.sh)

### 32K 单次归一化正式对照与下一轮测量

同一台 910C 使用固定权重、32K 冷前缀、C16、16 条预热和 32 条 1024-token 正式请求。单次归一化全部通过长度及编译稳态检查。吞吐由 68.1311 降至 67.6039 token/s，平均 TTFT 由 64.1818 降至 62.9252 秒，P99 由 125.5922 升至 135.2900 秒。平均/P99 TPOT 由 162.5/287.7 升至 171.7/316.7 ms/token。两臂各测一批，未标定自然波动，保留原配方。[原基线回执](deepinfer-pr285-formal-32k-qualified.json) · [候选回执](deepinfer-pr285-prefill-normalize-cold-32k-qualified.json)

基线从首 token 到响应结束平均 166.22 秒，占平均请求时延的 72.1%。如果这部分耗时维持不变，即使首 token 等待为零，C16 下的理论输出吞吐也至多为 98.57 token/s。vLLM 参考为 369.07 token/s。四个 DP 驱动进程的 NPU 前向计时均值约为 393 ms，覆盖 Prefill 和 Decode 两种轮次。现有数据支持优先定位 Decode 前向。主模型图重放、前向区间的设备活动及异步轮次归属还需单独核对。[实际阶段耗时及计算假设](deepinfer-pr285-cold-32k-host-decode-attribution.json) · [复算脚本](summarize_deepinfer_32k_decode.py)

两轮启动均确认 16 个 rank 完成主模型和草稿图捕获，原配方主模型记录到 1、2、4、5、10、15、20 行的图。当前 910C 不支持图内计时，原前向计时混合了 Prefill 和 Decode。诊断补丁按 Prefill、Decode eager 和图行数拆计，复用已记录的 NPU Event，在既有的输出事件同步后读时长。启动入口独立记录诊断范围和源码指纹，默认计分入口维持原参数。补丁已在固定源码通过应用检查和 CPU 流程验证，尚无真机分项结果。[启动与诊断回执](deepinfer-pr285-32k-graph-mode-scope.json) · [事件归类补丁](deepinfer-worker-forward-mode.patch)

Decode 按模式计时已放入独立真机队列，接在现有 head32 对照之后。队列复用原 32K 输入、编译缓存种子和整机双锁。诊断的 AISBench 文件标记为仅供诊断，队列采用单独快照，无需覆盖原压测脚本。[独立队列](queue_deepinfer_forward_mode.sh) · [计时复算入口](summarize_deepinfer_32k_decode.py)

DeepInfer PR #285 的 CP4 分片发生在 Prefill，Decode attention 中每个 rank 构造完整 64-head Q，输出投影也使用完整 8 组。用实际运行时的 packed MLA provider 比较 64 头与 16 头。5、20 个 query row 分别测试 SWA 和 SWA 加 FP4 CSA，四个 16 头分片拼接后全部与 64 头逐值相等。20 行 CSA 的单调用中位由 0.27835 降至 0.26645 ms，四种形状只提速 3.2%–4.5%。这些数字仅覆盖单卡 MLA，投影、通信及 MoE 仍需分别量化。[单卡回执](deepinfer-pr285-decode-head-shards-device.json) · [设备探针](probe_deepinfer_decode_head_shards.py)

32-head 分块在单卡 512 和 2048 query 行与单次归一化基线逐值相等。2048 行、65536 key 时，四次交错对照中位从 50.747 降到 28.4595 ms，正式对照仍在队列。独立的原生 SparseFlashMla 对有序、无重复的显式索引才得到有效结果。2048 行、65536 key、有序满行的三次计时中位为原 Triton 80.168 ms、原生路径 22.549 ms。原生路径尚需核对线上索引顺序及运行成本，在部分或空行沿用 Triton。[32-head 补丁](deepinfer-prefill-head-tile.patch) · [32-head 设备回执](deepinfer-pr285-prefill-head-tile-device.json) · [有序满行设备回执](deepinfer-pr285-prefill-native-sorted-long-device.json)

xLLM 的稳定 TopK 替代实现通过 12 个设备数值样例。256 query 行、131072 key、Top-512 的中位耗时从 12.396 增至 30.099 ms，另外两档也退化，因此停用。[实现补丁](xllm-csa2-stable-topk.patch) · [设备回执](xllm-csa2-stable-topk-device.json)

DeepInfer 256K 第二次复验的客户端时限为 5400 秒，服务端仍为 1200 秒。正式请求中 28/32 条满足 262144→1024。其余四条在 1204.85–1219.51 秒结束且没有用量字段。下一轮统一为 5400 秒。CPU 夹具已确认服务端短超时和正常生成两条路径，真实四条尾部请求待复测。[时限证据](deepinfer-pr285-256k-server-deadline.json) · [补测入口](queue_deepinfer_256k_http_retry.sh)

固定 SGLang 镜像的 DSPark 支持同轮混合 Prefill 和 Decode。256K 试验以实测 111.4364 token/s 的仅 Engram 配方为基线，并只加 `--enable-mixed-chunk`，目的是移植 vLLM 配方中共用每轮 token 预算的调度机制。实际冻结启动命令的参数对照通过，原队列在等待阶段已装载更新入口，性能和输出待实测。[启动参数回执](sglang-256k-engram-only-mixed-chunk-launch.json) · [启动入口](run_sglang_two_donor_smoke.sh) · [同机消融队列](queue_sglang_donor_ablation.sh)

主计分 910C 的 SGLang 256K Engram-off 消融通过正式 32/32 请求，输出为 97.0437 token/s。双供体同时启用时为 93.3139 token/s，原版为 101.4954 token/s。相较双供体组合，关闭 Engram 预取使等待和流式输出并行的区间减少 15.22 秒，平均及 P99 TPOT 从 106.9、243.4 降到 97.2、210.0 ms/token。平均 TTFT 从 55.62 增至 57.64 秒。FuseEP-off 稳态正式对照已完成，见下方四组比较。 [消融正式与 SQLite 复核回执](sglang-256k-engram-off-audited.json)

256K 冷前缀，C16，每组 16 条预热和 32 条 1024-token 正式请求。原版、仅 Engram、仅 FuseEP、两者同开的输出吞吐依次为 **101.4954、111.4364、97.0437、93.3139 token/s**。唯一改变的有效参数为 `SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE` 1→0。仅 Engram 比原版提高 9.79%，比两项同开提高 19.42%。平均与 P99 TTFT 为 55.6180、117.7333 秒，平均与 P99 TPOT 为 87.0、172.4 ms/token。首轮正式新增 12 份 `alloc_extend_kernel` 工件，已排除。发布分数来自同服务下后续无编译活动的完整复测。每组成绩来自一次测量。256K 后续优先用仅 Engram 配方，短档沿各自的有效记录。[原版 SQLite 回执](sglang-256k-original-audited.json) · [仅 Engram SQLite 回执](sglang-256k-fuseep-off-audited.json) · [四组同机比较](sglang-256k-four-donor-arms.json)

DeepInfer 的 W8A8 诊断采用 [PR #267](https://github.com/deepseek-ai/DeepInfer/pull/267) 的 `7c67f0617044ff416e63db73fe772e818a552a90`。上游回执使用 12 个逻辑设备和短上下文。[单机 HTTP 接入](deepinfer-serving/task18_deepinfer_service.py) 沿用该分支的请求、KV 和 state 生命周期。[HTTP 响应层](deepinfer-serving/task18_deepinfer_http.py) 基于项目公开提交 `d7b67f50625a92e35671bed981bb27edfb789e1b`，新增 AISBench 生成长度参数。本轮在 16 个逻辑设备上已验证 CP4 × DP4 下的 16-token 整模生成。TP4 切分、推测解码与 ACLGraph 仍需适配。

DeepInfer 的 [PR #285](https://github.com/deepseek-ai/DeepInfer/pull/285) 已在 910C 报告主模型图、草稿图和推测解码验证，公开数据覆盖 W4A8、CP16、DP1 和两条长上下文请求。固定源码还有 ModelSlim W8A8 读取与 MoE 路径，任务权重的三个草稿层、置信度头和 Markov 权重均在索引中。本任务已经用 CANN 9.2.0 ARM64 镜像编译并导入该分支宿主扩展，三个关键依赖补丁通过固定版本的适用性检查。设备运行仍需与已记录环境配套的 CANN 9.2.1、MC2 Python 和 packed SMLA/QLI 扩展，以及 W8A8 整模校验。DP 分配、EOS 控制和流式计时需在计分前核对。[910C 图与 W8A8 适配回执](deepinfer-pr285-a3-compatibility.json)

[PR #285 计分服务入口](deepinfer-serving/task18_deepinfer_pr285.py) 复用原 SSE 响应层，按轮询向 DP 驱动进程交付已分词的请求，转交 `max_tokens`、`min_tokens` 和 `ignore_eos`，保留原生引擎的 CP 控制和输出步边界。[CPU 回归](deepinfer-serving/pr285-transport-smoke.py) 在两个实际 Gloo 进程下验证三个流式请求、三个普通请求和一条预期的接纳失败。两个 DP 各完成三条请求。设备端计分还需验证实际接纳的 token、图路径和通信耗时。[传输验证回执](deepinfer-pr285-transport-receipt.json)

在 PR #285 指定的 vLLM-Ascend 固定版本上，已逐一应用并反向核对社区 MC2、QLI 两项、packed SMLA 及 W4 combine 补丁。原文件中 27 个补丁目标和三份构建入口均先通过 Git blob 校验。官方 CANN 9.2.1 A3 ARM64 开发镜像可以按摘要固定，另核对了 Foundry vLLM 参考镜像的构建历史标记。完整工具链和设备调用仍待验证。[依赖准备回执](deepinfer-pr285-provider-preparation.json)

该 xLLM CANN 9.1 镜像内为 torch `2.10.0+cpu`、torch-npu `2.10.0.post4+git5dd8ef3`、triton-ascend `3.2.2`。[构建兼容补丁](cann91-megamoe-build.patch) 在 `XLLM_DISABLE_CANN93_MEGA_MOE=1` 时屏蔽当前 TorchNPU 缺失接口的 MegaMoE 选项。对照配置的 fused MC2 为独立选项，运行效果仍待验证。

## 本轮真机与构建边界

DeepInfer PR #267 在 Engram 容量探测中需要 NumPy 数组。[类型修复](deepinfer-serving/engram-cache-profile.patch) 后，单设备探针在 270336 上下文长度构造了 4 条序列和含 padding 的 2161 个块。服务入口改用 `torch.inference_mode()`，并延后诊断堆栈抓取后，16 rank 整模生成完成。随后 32K 预热的一个 Prefill 批次中，单 EP rank 接收 66756 个路由项，超过默认 65536，服务退出。将容量增至 98304 后，模型重新就绪，但 16-token 冒烟请求 180 秒内无响应，未进入 32K 预热。已准备同镜像、EP16、模型维度的均衡合成小批对照，比较两种容量的设备同步和输出一致性。[MoE 容量探针](deepinfer-serving/probe_moe_capacity.py)

第一次运行探针时，16 个 rank 均进入 65536 档，算子报缺少 tiling 注册。探针已改用 DeepInfer 原生 runtime bootstrap，先配置自定义 OPP 再初始化 TorchNPU。第一次运行未形成有效容量对照，修正后已安排复跑。

修正后的单算子对照退出 0。65536 与 98304 两档各有 16 个 rank 通过设备同步，并且每个 rank 的输出均为有限非零值，跨容量精确一致。该对照使用均衡合成路由，仍需定位原生服务在实际首请求中的阻塞。服务入口可通过 `DEEPINFER_910C_TRACE_FIRST_REQUEST=1` 记录首请求前 32 轮的全局状态检查、执行和输出汇聚，计分保持关闭该开关。[MoE 容量实测回执](deepinfer-pr267-moe-capacity-receipt.json)

DeepInfer 在 98304 下的首请求追踪返回了 16 个 token。从第一轮 rank 0 调度记录到响应写盘约 106.25 秒。前 32 轮全部完成，具体预填充接纳轮次和首 token 时间仍未定位。下一次正式启动前用四条 16-token 冒烟请求覆盖四个 DP，随后运行原 C16 负载，正式计时关闭追踪。[首请求回执](deepinfer-pr267-first-request-trace.json) [四 DP 冒烟入口](deepinfer-serving/verify_dp_smoke.py)

四个并发冒烟请求已在真实服务全部返回 16 个 token，随后开始 32K C16 预热。该实例仍使用 CP4×DP4、EP16 和 98304 的 MoE 接收容量，原生服务诊断与运行边界见回执。[四 DP 冒烟回执](deepinfer-pr267-four-dp-smoke.json)

32K C16 预热实际运行 1,200.18 秒并由客户端超时终止，未进入正式计分。运行中抽查的 16 条连接在 96.585 秒内累计确认的字节数从 154,159 增至 175,775，说明响应仍在传输。这次预热没有通过请求及计时验证。后续继续准备具备图执行和草稿路径的 PR #285。[32K 超时回执](deepinfer-pr267-32k-warmup-timeout.json) [固定依赖源准备脚本](stage_deepinfer_pr285_provider.sh)

PR #285 的配套源码已在目标节点准备完成，归档 SHA、CATLASS 提交和五个补丁均通过核对。Ascend A3 算子打包已排队，使用固定 CANN 9.2.1 参考镜像中的 SDK，在原 vLLM 单机测量结束后使用 CPU 运行时编译。[源准备回执](deepinfer-pr285-native-source-stage.json) [算子构建脚本](build_deepinfer_pr285_native_provider.sh)

xLLM 的 Triton 构建门槛使用 Ascend 容器运行时映射一张真实 A3 逻辑设备，209 个测试通过、3 个跳过。主 CMake 目标也编译了同一 `mega_moe.cpp`，因此将兼容开关应用到该文件的两个编译入口。整机加载和四档压测待验证。

xLLM 完成主工程构建后，按 DSpark 四提案启动，16 个 rank 均在加载权重前触发分组 KV 保护条件。固定提交的 V4.1 推测解码路径尚未接入 C1/C2。[运行能力回执](runtime-capability-check.json)

[PR #2844](https://github.com/xLLM-AI/xllm/pull/2844) 已关闭且未合入，固定头提交 `217832057ee9875124bdb4f09bb7837378b20ef5` 的 4009 个非子模块文件均已通过 Git blob 校验。该版本接入 Python DSpark 与 C1/C2，PR 作者在单机 16 个 A3 逻辑设备上报告了 W8A8、DP4×TP4、EP16、Engram host offload 和 ACLGraph 的短档运行。当前 [四提案候选启动命令](launch_xllm_pr2844_ranks.sh) 将作者配方的五提案切换为四提案，按目标使用 16 并发、8192 prefill chunk、32768 全局 token 预算。启动后的生效参数、实际生成和四档性能仍待验证。

xLLM 读取权重配置中的上下文上限。候选将原始配置的 `text_config.max_position_embeddings` 从 1048576 设为 Foundry 的 270336，保留所有其他字段，包括 RoPE 缩放和原生 DSpark 设置。[配置准备脚本](prepare_xllm_context.py) 校验源 `config.json` 的 SHA-256 后，在本次部署目录内生成配置，并以符号链接引用原权重。在 910C 主机上核对了 142 个分片的文件身份与配置字段差异。设备实际启动后的配置与生成待验证。

固定源码归档需要补齐构建入口读取的 Git commit、tree 和子模块身份。[Git 元数据恢复脚本](restore_vendor_git.sh) 使用固定提交元数据，从已验证的归档恢复 Git blob 并复核提交。脚本引用同一任务目录内的 `source-tree`、`xllm-dsv41-pr2844/source`、`source-ready` 和 [子模块固定清单](submodules.tsv)，[Git blob 恢复工具](fill_archive_git_objects.py) 与脚本同目录。在 910C 主机上核对了根项目 4009、xLLM Ops 1709、FLA 1616 个 blob，复用原 Git 对象补齐其余必需子模块。实际构建对 [CATLASS 构建检查](catlass-optional-sources.patch) 做了窄范围适配，使两个使用相同固定提交的 include 副本共享测试和 DSL 子模块例外。

TileLang 在 910C 上生成了 13 组 manifest，核对到 1347 个非空编译对象。两组推测解码验证相关 manifest 均包含宽度 5 的编译对象。该回执覆盖提前编译阶段，服务端实效由后续整机生成和压测验证。[TileLang 阶段回执](xllm-pr2844-tilelang-receipt.json)

xLLM 固定依赖中的 A3 Flash Linear Attention wheel 已生成，校验了完整 ZIP 和 SHA-256。回执保留来源 revision、包名和内容摘要，便于复用同一工件。[FLA wheel 回执](xllm-pr2844-fla-wheel-receipt.json)

原构建已生成并安装 xLLM Ops 和 ops-transformer 两个 A3 算子包。外层等待退出 124 后，原 Docker 容器继续构建并退出 0，核对了 xLLM 二进制、DeepSeek V4.1 Python 模型和 `custom_xllm_math` 的固定版本标记。同镜像的 `ldd` 探针解析了 xLLM 二进制、包内 `_atb.so` 及配套 `libcust_opapi.so` 的动态依赖。整机生成仍待验证。[算子与主程序包回执](xllm-pr2844-native-package-receipt.json) [原生构建恢复脚本](resume_native_build.py)

CANN 9.1 的 `log/log.h` 由 SDK 的 `include/op_common` 提供。首次主构建中，QLI V2 metadata 与 Sparse Flash MLA metadata 的 ACLNN 宿主包装层缺少该包含目录。[构建补丁](cann91-cust-opapi-include.patch) 将同一 SDK 路径添加到 `cust_opapi`。用原镜像和已配置的构建目录重测 `cust_opapi`，三个此前中止的编译单元均生成对象，定向构建退出 0。按生成的生产链接参数另行生成 `libcust_opapi.so`，在同一 SDK 镜像执行 `ldd -r`，全部动态依赖解析成功。[定向编译和动态链接回执](xllm-pr2844-cust-opapi-receipt.json)

[整机启动脚本](launch_xllm_pr2844_ranks.sh) 接收部署容器的 `XLLM_PACKAGE_DIR`，将相同目录置于 CANN 初始化后的 `PYTHONPATH` 首位。初次设备启动时，CANN 登录 shell 前置了自身的 Python 目录，路径检查在派生 rank 前退出。修订后用同镜像 CPU 容器核对了实际 Python 包来源和 16 个模拟 rank 的路径传递。脚本继续核对邻接算子版本并记录摘要。NPU 生成由整机队列接续。[启动检查回执](xllm-pr2844-launch-package-probe.json)

修订后的 xLLM 在 16 个 rank 上加载了 W8A8 模型和包内算子，随后 fused MC2 初始化请求的 1,074,790,400 字节 HCCL 设备分配失败。下一次保留原 `0.93`、512 MiB HCCL 配置和四提案，设置 14 GiB 的 KV 缓存上限，按已保存的缓存探测预计多留约 2.7 GiB。先核对实际余量和真实生成，再核对最长档是否能按 16 并发完成。[MC2 初始化回执](xllm-pr2844-mc2-headroom.json)

14 GiB 复验初始化目标 KV 池 `[290, 35354, 17677]` 后，在 Engram eager 门控的 FP32 乘积处无法分配 642 MiB。10 GiB 复验的目标池为 `[290, 23724, 11862]`，已完成 8,192-token 预填充预热及三档图预热。实际 HTTP 请求以 11 个 prompt token 返回 16 个 completion token，输出文本非空。四档成绩和最长档并发仍待核对。[16 rank 生成回执](xllm-pr2844-10g-generation.json)

该 10 GiB 实例进入第一个 32K、C16、1024 输出的 AISBench 预热后，rank 12–15 都在 `dispatch_ffn_combine` 处无法分配 2.83 GiB，计分退出 1。下一轮使用 8 GiB 的 KV 上限，保留相同模型、四提案、预填充分块与测量并发。正式吞吐和最长档容量仍待验证。[诊断记录](xllm-pr2844-mc2-headroom.json)

8 GiB 实例通过短请求验证。首次计分入口误读前一轮冒烟标记，在发现既有计分目录后退出。修正为检查活动容器身份后，仅恢复计分进程，保留原实例。该实例随后发起实际 32K C16 预热，在 Engram FP32 平方归约处无法分配 1.25 GiB。下一轮使用 6 GiB KV 上限，仍需验证最长档的实际接纳容量。[计分实例核对脚本](wait_xllm_benchmark_run.sh)

[Engram 分行候选](eager-gate-row-chunking.patch) 复用原逐 token 算术，并通过 `XLLM_ENGRAM_EAGER_GATE_ROWS` 设置 eager 门控每次处理的最大行数。整批 WKV 和 ACLGraph 路径沿用原流程。补丁应用、语法与分块控制已验证，数值、显存与端到端性能仍待设备确认。当前 6 GiB 复验沿用固定源码。

固定源码下，6 GiB 的目标 KV 池为 `[290, 12092, 6046]`，短请求完成，32K C16 预热仍在 Engram 的 FP32 乘积处无法分配 1.25 GiB。后续维持 6 GiB，运行独立包内 4096 行的分行改动。包内二进制与原件同一 inode，原模型 Python 文件哈希保持一致。60 组 CPU Torch 闸门用例覆盖 mask、旋转和边界行数，输出逐元素精确一致。实际设备压测待验证。[数值对照脚本](check_eager_gate_rows.py) [显存实测回执](xllm-pr2844-mc2-headroom.json)

分行实例首次完成原 32K C16 预热，16 条均生成 1024 token，原始 SQLite 时钟和输入通过验证。预热墙时 237.28 秒，输出 TPS 为 69.0493，期间生成 15 个编译工件。正式阶段的 32 条中仅 17 条完成，15 条由 `RateLimiter` 返回 HTTP 429，正式阶段未计分。复验把 API 接纳上限设为 32，组批上限和客户端并发均为 16。[预热和失败回执](xllm-pr2844-row-chunk-32k-receipt.json)

API 接纳上限 32 的复验通过首个 32K 正式阶段。32 条请求均返回 1024 个 token，SQLite 峰值并发 16，正式窗口无编译，bRPC 限流与前缀命中增量均为零。正式结果为 **115.5281 TPS**，平均/P99 TTFT 为 60.854/200.464 秒，平均/P99 TPOT 为 68.4/208.9 ms/token。同机 SGLang 此档正式结果为 346.5489 TPS。当前对比分别基于一批 32 条正式请求。[xLLM 32K 原始指纹与时钟](xllm-pr2844-formal-32k-qualified.json)

32K 客户端同时存在等待首 token 与正在输出的请求时，xLLM 累计约 233.77 秒，SGLang 约 53.27 秒。xLLM 按到达顺序前 16 条的 TTFT 中位数为 110.42 秒，后 16 条为 2.39 秒。对应 SGLang 值为 8.50 秒和 3.37 秒。后续使用每轮 DP 预填充组批和请求进度核对差距来源。[计时复算入口](export_xllm_formal_timeline.py)

64K 正式阶段也通过原输入、32 条成功与 SQLite 实测峰值 C16 验证，输出 93.8962 TPS，平均/P99 TTFT 为 88.919/254.855 秒，平均/P99 TPOT 为 80.0/287.3 ms/token。同机 SGLang 此档为 257.3568 TPS。xLLM 同期原生服务平均 TTFT 为 88.618 秒，客户端为 88.919 秒；32K 的同一组数字为 60.703 和 60.854 秒。等待时间主要已在 native 请求统计内出现。[64K 正式与原生时钟回执](xllm-pr2844-formal-64k-qualified.json) [原生时钟复算](compare_xllm_native_client_times.py)

128K 预热完成了 16 条、每条 1024 token 的请求。正式阶段两个 rank 在 `dispatch_ffn_combine` 申请 2.83 GiB 工作区失败。本次复验保留 6 GiB KV、4096 行 Engram 和 C16，在现有 eager 分块路径给单次 EP 源的 tile 设 1024 行上限。EP16 和 top-6 下，每块接收容量的保守上界为 98304。四档复验按 128K、256K、32K、64K 执行，以便先确认长档容量。[128K 原件回执](xllm-pr2844-128k-mc2-boundary.json) [MoE 分块补丁](xllm-prefill-mc2-tile-limit.patch)

1024 行复验的 128K 预热通过，正式阶段工作区申请降到 1.42 GiB，失败 rank 当时余量为 1.35–1.39 GiB。本轮已用同一分块实现排队重试 512 行，每块路由容量上界为 49152。另备一份 Prefill 观测补丁，可在每 DP 的 TP leader 记录未填充的 DP 行数、Decode 标记和实际回放尾段，计划用于独立诊断。[1024 行实际回执](xllm-pr2844-128k-mc2-1024-trial.json) [DP Prefill 观测](xllm-dsv41-prefill-dp-observation.patch)

整机启动前，[设备认领助手](acquire_910c_node.sh) 沿用已有 16 个逻辑设备锁和设备空闲检查。遇到锁竞争或设备仍有进程时释放本轮锁并限时复查。已单独验证成功持锁和两类竞争回退，真机启动由原队列接续。

SGLang 原配方重编的四份算子 JSON 仅有对象 SHA 和编译位置字段不同。原压缩归档的元数据 SHA 和新算子构建回执均已核对。[核对并更新执行计划](reconcile_rebuilt_metadata.py) 保留原计划，其他资产仍使用原指纹。新算子运行及端到端结果按真机重测验证。

## SGLang 单机四档复跑

Ascend 910C 单机 16 个逻辑设备，Eco-Tech 1017 W8A8，C16，每档 16 条预热和 32 条正式请求，每条输出 1024 token。原 AISBench 验证器核对了输入、请求数、输出长度、SQLite 计时和设备占用。32K、64K 的首次正式试跑及 256K 的首次预热触发了 Triton 编译，计分采用编译监测通过的窗口。运行退出 0 后，[导出脚本](export_sglang_receipt.py) 从 SQLite 独立重算各阶段墙时、峰值并发和输出吞吐，保存 192 条脱敏请求时钟及原始文件指纹。[四档审计回执](sglang-single-4tier-audited-receipt.json)

| 输入长度 | 成功数 | 输出 TPS | TTFT 平均/P99（ms） | TPOT 平均/P99（ms/token） |
| --- | ---: | ---: | ---: | ---: |
| 32K | 32/32 | 346.5489 | 6954.8 / 14630.8 | 33.4 / 70.8 |
| 64K | 32/32 | 257.3568 | 15215.2 / 41395.2 | 39.9 / 93.2 |
| 128K | 32/32 | 164.6111 | 27269.0 / 55575.0 | 62.7 / 115.5 |
| 256K | 32/32 | 101.4954 | 55316.5 / 117467.8 | 94.5 / 166.4 |

四档正式路由均为各 DP 首批 4 条、全程 8 条。轮内空位改派分别为 2、2、1、0 次。256K 的 322.85 秒墙时中，258.31 秒同时存在等待首 token 的请求和正在输出的请求，最后一个首 token 到批次结束为 29.78 秒。这些为客户端时间窗和路由回执。[正式路由审计](sglang-20261205-formal-routing.json)

## SGLang Engram 融合候选

从 xLLM 移植独立流查表思路，将 G95 目标模型的一个较晚 Engram 查表提前发出。候选仅在启用 `SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH=1` 的非图预填充中选择已映射完整表的 NPU UVA 路径。原 Engram 投影和门控直接消费相同行，设备事件连接生产与消费，调度器已暂存的行、图内执行、空批次和发生尾段裁切的后续层沿用原路径。一次保留一个查表结果。

补丁针对本次实测使用的 G95 和 g31 两个覆盖文件，已通过应用和 Python 语法检查。模拟流确认了哈希生命周期、事件顺序及适用条件。真实设备上的数值、并发交互与端到端收益待验证。性能对照需要同时观察查表就绪到消费的重叠和端到端 TTFT、TPOT、TPS。[Engram 独立流查表补丁](sglang-a3-engram-lookahead.patch)

## SGLang FuseEP 路由缓冲区候选

从 DeepInfer 移植模型级临时缓冲区与跨流事件交接，用 `SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=1` 选择 G95 eager prefill 的复用路径。每个模型共享一组 expert ID、路由权重、布尔 mask 和专家计数缓冲区。路由输出按调用独立分配，现有精确容量计算继续执行。候选沿用单 rank 的 2048 行边界，按典型 target 布局计算缓冲区约 110 KiB。

已核对两个融合补丁可顺序应用在原始三份源码上并通过语法检查。模拟流验证了同流复用、跨流事件顺序、空行和设备切换。真机需要确认算子输出一致，并测量新增拷贝与减少的分配分别占用多少时间。[FuseEP 路由缓冲区补丁](sglang-a3-fuseep-route-workspace.patch)

目标节点已从 SGLang 四档实测时的三份固定源文件另行准备合并候选。原指纹与部署清单一致，候选的三份 Python 文件均通过编译检查。该准备步骤将文件绑定到已实测的源码版本，设备测试仍待执行。[合并候选指纹](sglang-a3-two-donor-source-receipt.json)

目标节点已生成独立运行目录和候选 Docker 参数，八份输入与已测运行目录共用文件 inode，源文件及算子按指纹复制，设备侧验收记录在新的目录生成。候选启动和四个长短请求验证已排队，先验证两个 Prefill 路径可执行，再比较端到端数据。[运行目录准备](stage_sglang_two_donor_runtime.py) [设备冒烟入口](run_sglang_two_donor_smoke.sh)

合并候选已经通过真机冒烟，四条 972-token 输入均返回 16 个输出 token。独立数值探针运行时会比较真实 Prefill 的异步查表行和原同步查表行，以及 FuseEP 的复用与原路由元数据。探针只记录首个有数据的检查，另有独立运行目录，设备复核已经排队。[真机冒烟回执](sglang-a3-two-donor-smoke-receipt.json) [数值检查准备](stage_sglang_numeric_probe.py)

独立数值检查在 16 个 rank 上通过。Engram 的 BF16 `[8, 24, 256]` 查表行与同步路径精确相等。FuseEP 的 `[243, 6]` 路由 ID、权重及 `[243]` 活动掩码分别与原路径精确相等。四条 972→16 请求均完成。正式运行目录已重新生成并使用原数据指纹，带时钟的测量入口可在相同配方下启动。[数值回执](sglang-a3-two-donor-device-numeric-receipt.json) [正式运行入口](run_sglang_two_donor_smoke.sh)

xLLM 压测入口取 `/vars?console=1` 的阶段前后计数差，检查实际接纳的 prompt token 合计、前缀缓存命中和 API 限流。真机复现了 bRPC 对默认 Python 客户端返回 HTML 的行为，加入 `console=1` 后读到纯文本。另留阶段观察器及复核入口，按原始 SQLite 时钟核对补采样点。[压测入口](run_xllm_aisbench.py) [计数观察器](observe_xllm_phase_counters.py) [保留数据复核](verify_xllm_retained_counter_phases.py)

原对照的 vLLM A3 镜像已核对 arm64 manifest 和 Foundry 记录的 Docker config ID。原配方复跑使用 [固定镜像回执](vllm032rc1-a3-oci-manifest.json) 中的 arm64 摘要，18 层的注册表压缩总量为 9.53 GB。[镜像准备脚本](stage_vllm_reference_image.sh) 将镜像先保存在任务目录，核对 manifest 后再导入 Docker 并核对镜像 ID。拉取排在同节点当前验证之后。

[vLLM 原单机复跑入口](run_vllm_reference_single.sh) 使用现有全设备认领、已有客户端测量锁和原 Foundry 启动验证。已在目标主机校验发布入口生成的 8 个阶段，输入并发 16，输出 1024。正式执行等待镜像导入并核对历史镜像 ID，待取得实测回执。

已在两个内网节点核对完整的 ARM64 缓存镜像 ID。压缩归档已完整传回，8,766,645,451 字节，通过 `zstd -t` 和 SHA-256 校验。导入排在当前 xLLM 计分之后，启动前再次核对本机镜像 ID。[归档回执](vllm032rc1-peer-source-proof.json) [归档准备](stage_vllm_reference_from_peer.sh) [镜像导入](import_vllm_reference_from_peer.sh)

512 行 MC2 复验通过了 128K/C16 预热。正式运行在 Engram `_apply_gate` 出现显存分配失败，rank 12 申请 322 MiB 时记录 229.66 MiB 可用，计分退出 1，服务回收退出 0。本轮 128K 无合格成绩，256K 尚未启动。[复验回执](xllm-pr2844-128k-mc2-512-trial.json)

vLLM 参考镜像通过 Docker 导入并回读固定 ARM64 镜像 ID。原配方的控制文件核对因宿主 Python 3.9 缺少 `hashlib.file_digest` 提前退出。在启动包装器补上等价的分块 SHA-256 后，原配方已通过冻结文件和模型指纹检查并生成启动命令。设备复跑已排队。[vLLM 单机启动包装器](run_vllm_reference_single.sh)

xLLM 的 128K 失败栈落在 Engram BF16 key 转 FP32。按实际四路、5120 宽计算，把 eager 分块从 4096 行降到 512 行，单次该张量理论大小从 320 MiB 降为 40 MiB。CPU 原方法和分块方法通过 66 个逐元素相等检查，其中实际宽度覆盖 512、513 和 1025 行及有无 mask。保持 MC2 512 行、6 GiB KV、C16 和 1024 输出的设备复验正在排队。[数值与配置回执](xllm-pr2844-engram-gate-512-receipt.json)

DeepInfer 的宿主扩展和已应用 A3 延迟加载补丁的 FlashMLA 在 CANN 9.2.1 ARM64 镜像通过 CPU 导入。首个算子安装包已构建，完整 A3 算子包和对应 Python binding 正按前序计分退出条件排队。单机入口将核对配套产物哈希，并使用 CP4 × DP4、EP16、四提案、目标和草稿图继续验证。[宿主回执](deepinfer-pr285-cann921-host-import.json) [单机入口](run_deepinfer_pr285_single.sh)

vLLM 原配方生成源已实测返回 1 token。首次 AISBench 调用在预热请求前因服务日志路径不一致退出。启动包装器现在把监测入口接到本次服务的真实日志，在目标节点调用原监测器验证成功。原单机八阶段复跑接在三框架主队列之后。[vLLM 恢复回执](vllm032rc1-observer-retry.json)

xLLM 的最新 CANN 9.3 A3 镜像有 9 个层与官方华为 SWR 底座的摘要及长度一致，共 5.08 GB。其中 4.57 GB 的最大层已按官方 Quay 摘要通过完整校验。在目标机独立工作树按顺序应用 [PR #2964](https://github.com/xLLM-AI/xllm/pull/2964) 八个编译兼容提交，并核对 Engram 和 MC2 分块源码指纹。其余镜像层、原生构建和整模运行继续验证。[镜像及源码回执](xllm-a3-cann93-source-staging.json)

xLLM 128K 在 C16 下完成 32/32 条正式请求，每条生成 1024 token，实际输入、冷前缀、SQLite 时钟和稳态检查通过。输出吞吐 103.8273 token/s，平均及 P99 TTFT 为 43.305 和 113.114 秒，平均及 P99 TPOT 为 107.3 和 233.6 ms/token。使用 CANN 9.1.0、PR #2844、512 行 Engram 和 MC2。256K 预热已接续。[128K 正式与时钟回执](xllm-pr2844-formal-128k-qualified.json)

同档 SGLang 原版为 164.6111 token/s，约为 xLLM 的 1.585 倍。本轮 116.54 秒墙时差中有 115.70 秒来自客户端同时存在等待首 token 和流式输出请求的区间差。逐轮 engine trace 仍需区分组批、队列和设备执行各自贡献。[SGLang 四档实测](sglang-single-4tier-audited-receipt.json)

xLLM 的 256K 预热完成 16/16 条和冷前缀核对，正式批次在 Decoder SWA 重放的 `hc_pre` 申请 1.88 GiB 时退出。2048 行候选仅分块混合多路 residual，仍一次按原顺序交给 KV 写入器。六个 CPU 数值对照逐元素一致，256K 真机仍待复验。[256K 回执](xllm-pr2844-256k-replay-hc-receipt.json)

官方 CANN 9.3 A3 的 27 个镜像层均已在 BAAI 校验，Docker 已回读精确 ARM64 image ID。CPU 前置验证核对 CANN 9.3.0、TorchNPU 2.10.0.post7 和 `cann_ops_transformer`。源码已应用 Decoder SWA 分块候选，原生构建在既有计分队列退出后接续。[镜像导入回执](xllm-official-a3-baai-image-import.json) [构建入口](run_xllm_cann93_build.sh)

DeepInfer PR285 的完整算子包及 Python 扩展已完成编译。CPU 隔离检查中，Torch、TorchNPU 和算子共享库可独立加载，两个 packed MLA API 符号均存在。Python 扩展的生成库初始化调用 `aclrtGetSocName`，并在构造字符串时退出。已按先设置实际 910C 设备再导入扩展的顺序排队验证，复用同一构建产物。[构建指纹与异常回执](deepinfer-pr285-provider-binding-device-precondition.json) [真机 ABI 检查入口](validate_deepinfer_pr285_provider.sh)

vLLM 0.32.0rc1 的 32K 原配方复跑通过。C16 下 32/32 条请求各输出 1024 token，输出吞吐 369.0704 token/s，平均 TTFT 8.673 秒，平均 TPOT 30.3 ms/token。重新读取 16 条预热和 32 条正式的 SQLite 时钟，逐条输入身份与稳态检查通过。首遍预热及计分分别生成 114 和 16 个编译工件，按原配方排除并重跑。本轮 vLLM 吞吐较历史单机 32K 高 0.46%，同机 SGLang 原版为 346.5489 token/s，客户端仅有流式输出活动的时间分别为 27.13 和 38.03 秒。[vLLM 32K 正式与逐条时钟](vllm032rc1-single-32k-qualified.json)

vLLM 原配方的 64K 正式批次完成 32/32 条，输出吞吐 215.9573 token/s，平均 TTFT 18.024 秒，平均 TPOT 50.2 ms/token。结果和时钟从原件重算，符合 C16、1024 输出与稳态要求。同档历史基准为 237.7842 token/s，本轮下降 9.18%。同机 SGLang 原版为 257.3568 token/s。[64K 正式与逐条时钟](vllm032rc1-single-64k-qualified.json)

按本轮 SGLang 四档复跑的客户端时钟计算，单以 SGLang 自身的成绩作分母，要提高 50% 吞吐须分别缩短 31.52、42.44、66.35、107.62 秒。在其余区间保持原样的假设下，64K 及以上即使去掉全部纯流式输出区间，也达不到相应的墙时上限。下一轮逐批采样优先覆盖仍有请求等待首 token 且其他请求正输出的区间，记录 DP 逐轮组批、实际 Prefill token、每轮输出 token 和等待时长。三框架正式成绩齐全后冻结实际分母。[墙时预算与分段](sglang-fusion-50pct-wall-budget.json)

vLLM 原配方 128K 完成 32/32 条、C16、1024 输出，稳态和 SQLite 时钟核对通过。输出吞吐 121.9227 token/s，平均 TTFT 35.968 秒，平均 TPOT 77.5 ms/token，同档 SGLang 为 164.6111，xLLM 为 103.8273 token/s。历史 vLLM 基准为 144.3875 token/s。[128K 正式与逐条时钟](vllm032rc1-single-128k-qualified.json)

DeepInfer 在独立节点保留了一次单卡映射诊断。已取得空闲物理卡的两份逻辑设备锁，固定镜像仍未枚举到 NPU，测试在加载模型前退出。主节点的 ABI 验证沿用已跑通的 vLLM 宿主驱动映射，并在整机独占后选定逻辑设备。两台 910C 在本轮盘点时整机空闲，双机正式启动前仍需同步核对占用。[单卡验证回执](deepinfer-pr285-peer-device-mapping-receipt.json)

vLLM 原配方完成全部四档。256K 的 32 条正式请求均通过，输出吞吐 66.0263 token/s，平均 TTFT 87.610 秒，平均 TPOT 139.2 ms/token。八阶段 192 条 SQLite 请求时钟均已独立复算。同机 SGLang 原版相对本轮 vLLM 的四档吞吐变化为 −6.10%、+19.17%、+35.01%、+53.72%。对照分母来自本轮 vLLM 原配方，SGLang 融合目标仍需三框架完整基线。[四档校验索引](vllm032rc1-single-four-tier-audit.json)

DeepInfer 的配套扩展已在实际 Ascend910_9382 设备通过注册检查，验证 8 个算子 schema 和 2 个 packed MLA 符号。整模首试停在 Python 的 TileKernels 导入。TileKernels 2.1.0、TileLang 0.1.15 及缺失的兼容 ARM64 wheel 已按官方发布元数据固定并发起补齐。[设备 ABI 回执](deepinfer-pr285-provider-a3-device-abi.json) [TileKernels 2.1.0](https://pypi.org/project/tile-kernels/2.1.0/)

两台 910C 分别完成原始 1P1D Prefill 与 Decode 的只读模型指纹和原配方 argv 检查。各 16 个逻辑设备配置已有回执，固定 vLLM 镜像正在目标节点准备。真机仍需同期检查占用、角色启动、实际 Mooncake KV 传输及计分。[双机准备回执](foundry-1p1d-candidate-role-preflight.json)

xLLM CANN 9.3 的 CPU 原生构建在 TileLang 的自动设备识别退出。新增受校验的显式 A3 编译目标并保留默认检测。回执覆盖补丁适用和参数校验，新版构建继续排队。[原生构建入口](run_xllm_cann93_build.sh)

DeepInfer 的 9 个 wheel 已按锁逐个校验，安装在任务私有目录。TileLang、TileKernels、orjson、posix_ipc 和 tabulate 的真实导入通过，W8A8 服务已进入权重加载。启动日志有部分 NUMA 元数据告警，实际 CPU 绑定仍需核对。xLLM 的显式 A3 CPU 构建进入 TileLang 后仍需要活跃的 SoC，已改为排队使用实际设备。[依赖与整模状态回执](deepinfer-pr285-pinned-python-runtime-receipt.json)

DeepInfer 进一步完成权重加载，并在构建运行时模块时出现 fatal NPU OOM。确认的一个失败点位于 BF16 `Wv` 的设备端转置拷贝，申请 66 MiB。宿主摆放候选先在 CPU 生成同布局的数据，释放原 NPU 权重引用后再迁回。三个 BF16 布局 CPU 对照逐元素一致。设备重试已排在实际设备启动的 CANN 9.3 xLLM 构建之后。[显存与数值回执](deepinfer-pr285-wv-layout-hbm-receipt.json)

1P1D 两侧的固定 vLLM 镜像直拉均达到超时，已开始从任务内已校验的压缩归档传送。接收侧需再次通过 SHA-256 和完整镜像 ID 核对，随后才能进行双角色验证。

已在 Prefill 和 Decode 两台候选宿主确认固定压缩镜像归档开始入站。传输完成后执行 SHA-256 校验、Docker 导入与 ARM64 image ID 核对。[受限传送入口](stage_pd_cached_vllm_image.sh)

新版 xLLM 计分使用固定 CANN 9.3 A3 镜像和构建产物指纹，先测 256K，再按原协议覆盖 32K、64K、128K。C16、1024 输出、原始输入文件和冷前缀检查保持一致。[计分入口](run_xllm_cann93_bench.sh)

两台 1P1D 候选宿主均完成固定 vLLM ARM64 镜像导入。Prefill 侧另核对了八份原始输入和八份 AISBench 配置。正式 PD 仍待双机完整空闲和主阶段进度。[数据准备入口](stage_pd_vllm_workload.sh)

SGLang 诊断使用独立复制的融合运行时，锁定当前服务 scheduler 来源，已验证 128K 和 256K 的原始请求。入口经过 C16 HTTP 夹具验证，诊断轮的一个 RID 关联逐批选中、worker forward 和输出进度。正式计分的运行时未插桩。诊断队列等待本轮正式计分终态。[诊断与旁路验证回执](task18-diagnostic-and-peer-readiness.json)

DeepInfer Wv 绑定、源码和依赖的完整包已在同驱动 910C 备用节点通过校验，备用运行只请求 16 token 的短生成。主节点继续用于同机正式比较。[备用节点入口](stage_deepinfer_peer_smoke.sh)

采用 Wv 宿主布局后，DeepInfer 备用节点启动在 W8A8 MoE 的 `w13` NZ 转换申请 542 MiB 时退出。候选先将两个原始投影迁至宿主并释放设备端原布局，再逐个调用配套算子的 NZ 转换。两组 910C 实测中，两个 NZ 张量的逻辑 INT8 元素、格式和三个尺度张量均相等。较大形状的显存分配峰值从 403159552 字节降至 201831936 字节。主节点已匹配验证用源码摘要，整模分配和正式性能待实测。[MoE 布局回执](deepinfer-pr285-a3-moe-layout-receipt.json)

联合两处权重布局改动后，93% 显存预算的 16 个 rank 有 8 个剩余 KV 预算为负。引擎将各 rank 的非负页数求均值再向下取偶数，实机报告 70 块，启动长度上限 7168。保留 CP4、DP4、EP16、最大长度和原调度参数，调整为 97% 后，16 个 rank 测得 2.20 至 2.48 GiB KV 预算，共享页数设为 11902，图预热完成，四条并发短请求各生成 16 token。实际 256K 接纳和四档计分仍待验证。[显存预算与短生成回执](deepinfer-pr285-kv-budget.json)

固定 CANN 9.3.0 镜像的 xLLM 原生构建在 `cust_opapi` 编译 `quant_lightning_indexer_v2_metadata_va` 时找不到 `log/log.h`。同一镜像在 `include/op_common/log/log.h` 提供该头文件。复用已有的 include 路径补丁，在现有构建树完成 `cust_opapi` 目标，完整引擎续编已排队。[include 补丁](cann91-cust-opapi-include.patch) [构建入口](run_xllm_cann93_build.sh) [接续队列](queue_xllm_cann93_resume.sh) [定点回执](task18-cann93-opapi-and-trace-peer.json)

SGLang 的独立 256K 诊断已在备用 910C 验证固定镜像、六份权重控制文件和 128K/256K 两套输入。运行时只重定位宿主挂载，将 scheduler 重新应用埋点后逐字节比对。诊断沿用 C16 和每条 1024 输出，单独保留事件。[备用节点准备](stage_sglang_trace_peer.sh) [诊断入口](run_sglang_mixed_trace.sh)

256K 诊断实际完成 32 条请求。目标所在 DP 的四个 TP rank 一致记录了 32 轮 Prefill 和 280 轮 Decode。选中目标的下一批先于当前结果回收提交时，128 次回收等待中位为 61.815 ms。下一批未覆盖目标的 152 次为 855.779 ms。这是重叠循环中的主机边界，尚需为其配对下一批模式与设备执行。[诊断回执](sglang-a3-fusion-256k-mixed-trace.json) [摘要脚本](summarize_sglang_mixed_trace.py)

重算 xLLM CANN 9.1 和 SGLang 原版 128K/C16 流式原件。xLLM 在 84.030 到 189.965 秒之间没有输出帧，区间起点有 11 条已开始输出、5 条仍等首帧。SGLang 最长帧间隔为 0.862 秒。服务端完成行与客户端完成时刻按顺序吻合至 1.16 ms，流式间隔不提供 xLLM 设备核因果。[xLLM 请求完成与流式回执](xllm-pr2844-128k-server-completion.json) [对照与图显存回执](task18-128k-stream-and-deepinfer-graph-headroom.json)

DeepInfer 主节点 97% 实际分配 11028 个 KV 块，MHC pre 图捕获申请 210 MiB 时剩余 162.80 MiB。96.4% 候选按原测量估算可多留约 0.368 GiB，约 9160 个块，仍需验证图捕获和实际长档准入。[接续入口](queue_deepinfer_graph_headroom.sh)

备用节点已核对 CANN 9.3 官方镜像、同路径构建树与转运时遗漏的传递 Git 对象库。备机只为编译使用一个物理设备的两份逻辑锁，容器仅映射其中一个逻辑设备，实测 `Ascend910_9382`，已进入 AscendC 编译。正式计分沿用主节点和整机锁。主节点可在验证完整包、镜像、源码和长档补丁后直接接续。[备用编译回执](xllm-cann93-peer-build-preflight.json) [包回收入口](fetch_xllm_cann93_peer_package.sh)

后续 SGLang 诊断补记进入目标回收等待窗口的下一批本地模式、DP 同步后的 Extend 标记与主机提交耗时。CPU 夹具通过已提交其他请求 Prefill 和直接回收两种路径，已对实装 scheduler 再次生成埋点文件。[后续观测补丁](sglang-following-batch-trace.patch) [验证回执](sglang-following-batch-trace-preflight.json)

另一台 910C 已核验同样的 SGLang 运行时、六份模型控制文件和两套长输入。两处旧锁目录都缺少部分逻辑设备条目，已保留运行资产等待整机资源，未在该节点发起压测。[备用节点准备回执](sglang-second-peer-staging.json)

按原 Foundry 角色的追加开锁方式复测后，第二备机无进程快照仍有多个逻辑设备占用大量 HBM。SGLang 在模型创建阶段申请 564 MiB 退出，DeepInfer 以 `aclInit` 507899 退出，均未到正式负载。长模型整机入口增加 16 路 HBM 快照检查。主节点资源等待到期时可接续同机正式队列。[显存与失败回执](sglang-deepinfer-peer-hbm-preflight.json) [队列接续](queue_sglang_formal_after_resource_wait.sh)

已完成的 256K 诊断日志可核对四个 DP 各 256 个 8192-token Prefill 块，共 8388608 个新 token。按 4 条运行中的请求分组，最后一轮已记录的 Prefill 前后，日志中的草稿接受长度中位数为 4.19 与 4.575，吞吐中位数为 179.05 与 289.44 token/s。这些周期样本用于选取后续观测点，正式吞吐和设备归因仍由同机数据验证。[日志回执](sglang-a3-fusion-256k-prefill-pressure.json) [复算入口](analyze_sglang_prefill_pressure.py)

DeepInfer 96.4% 接续队列以主节点 SGLang 正式尝试的终态为前置。备用节点编译 xLLM 时，主节点如果已有整机空闲窗口，可以先启动 DeepInfer 图捕获及四档验证。正式执行通过已有整机互斥锁调度。[接续入口](queue_deepinfer_graph_headroom.sh)

CANN 9.3 的 xLLM 正式仍优先跑 256K。若同一构建通过短生成、实际进入 256K 后发生 NPU 显存分配失败，接续队列会重启同构型服务，保留原失败证据并继续取得 32K、64K 和 128K 数据。256K 单独继续验证。[接续入口](queue_xllm_cann93_short_after_long_oom.sh)

32K 历史最佳与同配方复跑的 32 条请求按 ID 和输入哈希完全对齐。平均首帧时间约为 6.99 与 6.95 秒，平均流式阶段约为 28.80 与 34.14 秒。超过 250 ms 的帧间隔每条平均累计从 13.57 增至 17.85 秒。来自 AISBench 客户端的帧数只表明传输粒度，接受率与设备执行仍需引擎证据。[配对复算](sglang-32k-matched-stream-reproduction.json) [复算脚本](compare_sglang_32k_reproduction.py)

同一 256K 目标请求的 32 个 8192-token chunk 每八个成组，四组 worker 前向主机调用中位数分别为 717.449、746.748、787.561、844.042 ms。Prefill 选批、派发间隙和结果处理的区间并集为 232.678 ms。后续设备追踪可对照相同 chunk 的早期与末期上下文，并核对同轮的 DP 工作量。[按上下文分组的回执](sglang-a3-fusion-256k-context-timing.json)

CANN 9.3 原生构建的四个 KDA Prepare 目标已完成。首个失败来自 `CausalConv1d` BF16 变体，OPC 采用了 `fla_npu` 同名 12 输入定义，而生成的 xLLM 算子有 8 个输入。在一次性构建容器里仅移除 FLA 的同名条目，保留其他 33 条定义。整包复编已通过 `causal_conv1d_ascend910_93_0/1` 两个目标，BF16 的 JSON 和目标文件与定点复编的 SHA-256 一致。完整引擎仍在编译。[复编回执](xllm-cann93-causal-conv-registry-repair.json) [构建时处理](isolate_xllm_cann93_op_registry.py)

刷新后的官方源码已移除旧 `third_party/xllm_ops` 注册来源，保留命名不同的 `XllmKernelCausalConv1d`。A3 FLA 26.10.0 wheel 的 OPP 元数据仍包含 12 输入 `CausalConv1d`，摘要与旧构建的冲突元数据一致。新版主线将先使用完整注册表验证编译。新版镜像分层下载可复用旧目录中经 SHA-256 验证的层。[新版源码和 wheel 核对](xllm-a3-refresh-causal-conv-preflight.json) [镜像下载入口](stage_official_xllm_a3_blobs.py)

固定新版源码仍要求 Engram 以 FP32 scale 加载，1017 W8A8 权重使用 F8_E8M0。共享的 UVA 和 E8M0 补丁可直接应用。其上新增 512 行可配置的 Engram gate eager 分块，ARM64 Torch CPU 对照的 24 个 BF16 用例逐值一致，覆盖尾块、掩码、QuaRot 和图模式旁路。旧 MC2 行限制和 SWA 回放分块需按新版调用路径重新定位。[新版分块补丁](xllm-a3-current-engram-gate-chunking.patch) [源码和数值回执](xllm-a3-current-engram-preflight.json)

BAAI 的 Git 拉取和 HTTPS 归档下载超时后，官方 Codeload 归档与 16 个固定 serving 构建依赖的 Git 对象包经堡垒机送达。目标机对照 Git tree、commit 与父仓库的 gitlink 完成检查，源码准备退出 0，两份 1017 补丁已应用。旧启动脚本用到的 37 个参数中，新版声明 35 个。新版 1017 补丁通过 `XLLM_V41_ENGRAM_SHM_DIR` 配置 Engram 主存卸载，旧 SWA bounded replay 开关的等效执行路径待真机核对。[源码准备入口](stage_xllm_a3_current_source.sh) [生成依赖包](prepare_xllm_a3_serving_packs.py) [恢复依赖](restore_xllm_a3_serving_packs.py) [源码和参数核对](xllm-a3-current-source-transport.json)

新版 A3 镜像的最后一层已通过本地摘要检查并经堡垒机送达，主节点与首个备用节点均验证固定 Quay 清单的 29 个条目。主节点导入等待既有共享锁。首个备用节点使用 Docker 原生归档导入，Docker config ID、ARM64、CANN 9.3.0 与 CPU Torch 检查通过。单卡容器可见逻辑设备 14 的设备文件，ACL 初始化返回 500000，设备计数返回 507899，原生构建在设备检查阶段中止。另一个已用于原生编译的备用节点有符合锁约定的可用物理卡，已开始复制固定镜像与源码。[分层和 ACL 回执](xllm-a3-official-image-tag-refresh-20261206.json) [镜像核验与导入](stage_xllm_a3_current_image.sh) [备用节点准备](stage_xllm_a3_current_build_peer.sh) [原生编译](run_xllm_a3_current_build.sh)

DeepInfer 96.4% 备用图捕获验证可在四条短请求通过后继续发一条固定 256K/1024 请求，核对真实输入、输出和长度终止。该单请求用于定位长上下文容量，四档计分继续使用整机同机配方。[冒烟入口](deepinfer-serving/verify_dp_smoke.py)

第二备用节点使用最新官方镜像通过 ARM64 CPU、单可见 A3 设备和 ACL 检查，已进入 TileLang 原生编译。引擎收包核对实际镜像 ID、Git 版本、补丁和传输清单。新版启动沿用已声明的 35 个旧参数，通过共享 Engram 路径传递卸载配置，并登记新的算子目录。两种版本的 16 rank 启动参数均通过 CPU 夹具。主节点收到引擎及镜像后，继续原四档 AISBench。[引擎收包](fetch_xllm_a3_current_peer_package.sh) [正式队列](queue_xllm_a3_current_formal.sh)

首次新版构建在 TileLang 输出写入后，因 CMake 下载 glog 0.6.0 失败而退出。已按源码声明的 URL_HASH 补齐现有下载缓存。在与原生构建相同的容器安全配置下，断网 CPU 构建成功生成并校验 `libglog.a`，随后用原源码、镜像、设备锁和构建目录重启了完整构建及主节点收包队列。[下载缓存接续](seed_xllm_a3_current_glog.sh) [构建回执](xllm-a3-official-image-tag-refresh-20261206.json)

新版复编实际通过 `XllmKernelCausalConv1d` 和 `XllmKernelCausalConv1dQkv` 两个 AscendC 目标，读取四个变体的目标文件和元数据摘要。构建容器内的 FLA 26.10.0 OPP 仍保留原 `CausalConv1d`，注册表摘要与官方 wheel 相同。三框架当前入口及各自的并行与调度参数见 [单机混部对照契约](single-node-contract.md)。[算子编译回执](xllm-a3-refresh-causal-conv-preflight.json)

AscendC 的 proto 和 opapi 通过后，整包构建遇到 Cargo registry 域名解析失败。用 Cargo 1.96.0 按原 manifest 锁定 safetensors 与 tokenizers 的依赖，共打包 91 个 crate。目标机在相同 ARM64 镜像内断网编译了两个 Rust 库。原整包入口仍会触发未继承离线配置的 CMake 自定义目标，第二次从正式 CMake 目标断网执行已退出 0，两个库的摘要保持一致。接续入口核对两份已完成的 NPU 内核产物，并把离线设置传给原配置、编译及打包流程。整包回执待取得。[恢复入口](build_xllm_a3_current_rust_offline.sh) · [离线回执](xllm-a3-current-rust-offline.json) · [safetensors 锁文件](safetensors.Cargo.lock) · [tokenizers 锁文件](tokenizers.Cargo.lock)

原生整包越过 Rust 后，Triton 子进程在生成第一个 l2norm 二进制时找不到 `libtorch_npu.so`。自定义编译入口补回固定镜像入口配置的 Torch 与 TorchNPU 库目录。在同一 A3 卡和构建目录复验后，CMake 生成了 45 组 `.npubin` 与 JSON 元数据并写出完成标记。整包接续进入后续 C++ 目标。[Triton 回执](xllm-a3-current-triton-and-dspark.json)

新源码的 C++ 草稿规划从 `config.json` 根对象读取 DSpark 噪声 token 和目标层，1017 权重把两项放在 `text_config`。新版启动用现有的临时模型视图提供 `128799` 与 `[37, 38, 39]`，继续使用四个提案和原始分片。已在 BAAI 真实权重上离线核对两个视图的字段和分片链接，整模启动与草稿执行待验证。[模型视图](prepare_xllm_context.py) · [16 rank 入口](launch_xllm_pr2844_ranks.sh)

整包在链接 Triton 与 TileLang 静态库后，遇到 Mooncake etcd 的 Go 模块代理解析失败。按实际固定 `go.sum` 下载 143 份代理记录并校验传输。在同一正式 A3 镜像断网运行原 `build_etcd_wrapper` 后，Go 模块核验通过，`go.mod` 与 `go.sum` 摘要一致，产出 AArch64 `libetcd_wrapper.so`。整包沿原 CMake 路径接续。[离线组件回执](xllm-a3-current-mooncake-go-offline.json) · [固定代理准备](prepare_mooncake_etcd_file_proxy.py) · [原生目标验证](build_xllm_a3_mooncake_go_offline.sh)

新版本的计划部署入口也曾跳过镜像初始化。用固定 ARM64 镜像和实际驱动挂载做断网对照，原入口按名字加载 `libtorch_npu.so` 失败，执行官方入口后成功。新版正式入口采用官方初始化，并显式选整包自带的 Triton 二进制。已在构建节点部署整包完成后的 CPU 检查，读取链接器输出和 `xllm --help`。整模和正式负载仍需实际 910C。[加载对照回执](xllm-a3-current-runtime-entrypoint.json) · [四档启动](run_xllm_cann93_bench.sh) · [整包检查](verify_xllm_a3_current_runtime.sh)

新版完整引擎 04:42:33 构建退出 0，固定官方 A3 镜像与源修订的校验均通过。AArch64 引擎为 579937768 字节，包内含 45 个 Triton 二进制。主节点收包核对了传输清单和 1768 个实际文件，并读回一致的引擎摘要。构建节点的无设备断网检查验证了 ELF 动态链接和 `xllm --help`。主节点已完成固定镜像导入，1017 短生成与四档仍待整机。[完整引擎回执](xllm-a3-current-native-package.json)

用正式节点已接收的引擎和固定 A3 镜像核对了实际 16 rank 启动入口的 35 项参数及其值。无设备场景的原生解析拒绝了非法参数，允许的参数已走到下一步 CPU affinity 的 NPU 设备枚举。整机短生成和性能待实测。[实际参数核对](xllm-a3-current-rank-flag-cpu-check.json) · [复核脚本](verify_xllm_current_rank_flags.py)

备用构建节点的同版 A3 镜像、真实引擎和 142 份模型分片已核对。主节点旁路守候在备用整机可用时复用原 16 路启动入口，完成相同 16-token 短生成即退出并清理服务。主节点正式服务若先启动，守候结束。正式三框架数据仍由共同节点采集。[备用短生成准备回执](xllm-a3-peer-smoke-readiness.json) · [守候入口](watch_xllm_a3_peer_smoke.sh)

主节点镜像导入因共享锁等待期满退出 73。持久入口沿用原设备池与 AISBench 锁，在锁冲突时接续，导入错误保留终态。[镜像导入队列](queue_xllm_a3_current_image_import.sh)。后续沿用备用构建节点验证过的物理卡对协调范围，保留两套设备锁与原计分锁。主节点 05:20:43 导入退出 0，Docker ID、ARM64、CANN 9.3.0 和 CPU 张量检查通过。[主节点导入回执](xllm-a3-current-primary-image-import.json)

备用 910C 的 copy-ready 诊断已取得完整设备和双锁并开始加载模型。解析按各 TP rank 的 native step 关联下一批模式、全局 Extend 与上一结果拷贝就绪，分别统计回收等待和下一批的主机调用耗时。两段独立 Prefill 采样在该实际诊断的解析成功后接续。阶段回执只记录诊断运行和准备，正式性能仍用独立的无埋点压测。 [诊断接续回执](sglang-copy-ready-device-followup.json)

诊断客户端按请求序号保存两类输出文本的 SHA-256，分别覆盖正文和推理文本。哈希以到达顺序累积，SSE 分帧变化不影响相同文本的摘要。采样和候选使用同一份可选 SSE 观察补丁，已有四档 AISBench 口径照旧。摘要对照仍需候选完成。[客户端验证回执](sglang-diagnostic-stream-digests.json) · [观察补丁](sglang-trace-output-observer.patch)

首段设备采样曾在模型就绪后因旧 G48 rank 回执冲突退出。已将输出移入每次诊断的独立目录，保留原回执及显式 arming 标记。重跑通过模型启动并写出新 G48 回执，随后另一处硬编码的 vendor-hit 文件遇到旧回执。为其单独挂载每轮输出目录，并在固定镜像中验证新挂载和两个旧回执的摘要。固定镜像内的 DSpark 支持异构 DP 轮，原计划会禁用两类图执行。CPU 测试核对四路假定 token 计数及本地视图。后续诊断队列等待两段原配方设备采样，随后验证单一协调开关。当前尚无该候选的设备结果。 [采样恢复与候选回执](sglang-g48-isolation-and-dp-coordination.json)

两段 Prefill 已完成同口径设备复算。第 32 个 chunk 在已调度 253952 个 prompt token 后执行，目标 TP8 与首段 TP4 分属同主机不同 DP 组。设备区间覆盖由 623.323 增至 832.493 ms。两段各有 8 次 VllmAscendQuantLightningIndexerV2，覆盖由 4.617 增至 166.631 ms。DispatchFFNCombine 由 98.497 增至 151.658 ms，SparseFlashMla 两段均约 68 ms。该组现象用于选择长上下文索引和调度的进一步对照。

已核对实际 SGLang 绑定和 DeepInfer PR #285。两者都调用社区 QLI v3，SGLang 在当前配置按 query row 分片并走 mask mode 3，DeepInfer 把每个 query 作为单 token 序列并以压缩后前缀调用 mask mode 0。最新版 xLLM 整包中的 CSA2 源码沿用分块评分、候选掩码和稳定排序。

用已绑定原始 CSV 行的设备轨迹复算 256K/1024、C16 的首段与第 32 段 Prefill。首段和第 32 段各执行 3 次直接索引、1 次候选生成和 4 次候选复用，设备区间分别为 0.977 / 38.466 ms、0.628 / 30.450 ms 和 3.013 / 97.715 ms。第 32 段的复用占该段 QLI 区间 58.6%，占采样 rank 的设备活动并集 11.7%。[逐次计时与 CANN 指标](sglang-256k-qli-candidate-modes.json) · [复算脚本](summarize_sglang_qli_candidate_modes.py)

第 32 段中，候选生成与单次复用的 CANN `aic_mac_time` 分别为 10.524 ms 和 10.542–10.544 ms。已核对的社区 arch22 实现先读取矩阵计算结果与 K scale，再在向量阶段施加候选掩码。下一步在相同输入和候选块下对照评分前筛块，观察矩阵计算与算子耗时能否下降。保持 2048 个本地 query row，逐值核对 TopK 索引及长度，并覆盖候选不足时的原有补位规则。实际读页、可跳过比例和端到端收益均待验证。

用逻辑设备、stream、task ID、设备起点和时长把这 16 次调用关联到 CANN 原始任务表。两轮都命中同一个编译符号，启动记录优先挂载的算子文件 SHA-256 与已归档的直接生成候选掩码版本一致。该补丁已经覆盖这两段测量。新增的诊断入口在最后一段只采样每个 attention TP 组的首个 rank，统计候选覆盖的 key 和 4×2048 评分块，保留有效候选不足 512 的计数。CPU 夹具覆盖重复块、padding、因果尾块和跨组边界。真实模型的占用率仍待采集，采样会发生设备到主机拷贝。 [运行符号绑定](sglang-256k-qli-native-identity.json) · [复算入口](verify_sglang_qli_native_identity.py) · [采样代码](sglang_qli_candidate_work.py) · [可选挂载补丁](sglang-qli-candidate-work.patch)

采样时将补丁应用到固定运行时的 `qli_local_preparation.py` 副本，将采样模块放入现有 `trace-tools`，用 `TASK18_SGLANG_QLI_WORK_OVERLAY` 传入该副本，运行 262144 输入的 `isolated` 诊断。采样入口单独产出 `events/qli-work`，本次 CPU 夹具已核对开关与挂载。 [诊断入口](run_sglang_mixed_trace.sh)

同开关状态的两段诊断均完成 32/32，按输入摘要和序号配对后，仅 1 条渲染输出摘要一致。镜像中的文本完成接口逐帧返回增量。实际变动的环境项为采样步骤和追踪 ID，根因仍需核对。DP 候选已按单一开关启动，后续同样的诊断配方将无设备 profiler 地复跑关闭开关的控制组。[设备及输出对照](sglang-256k-prefill-window-pair.json) · [输出配对入口](compare_sglang_diagnostic_wave.py)

关闭 DP 协调和设备 profiler 的控制已按同一 256K/1024 负载完成 32/32。复查实际服务全局 seed 与前两次相同。该控制与每次带采样的基准分别只有 1/32 条渲染字节摘要完全一致。诊断重跑仍沿这一配方单独核对输出和混合轮模式。 [无设备采样控制](sglang-256k-unprofiled-dp-control.json)

DP 协调候选在服务就绪后触发 Engram 尺寸断言。三个五 token 的验证块在混合 DP 轮被填充至 16，旧哈希器把尾部也当作真实 token。修复只在协调标记和填充前计数同时成立时复用现有的尾部屏蔽。固定镜像内的 CPU 夹具通过三种 padding、真实行逐值一致与历史保持检查。关闭开关的未采样控制正在运行；补丁候选随后接续。 [候选失败与修复验证](sglang-dp-coordination-verify-padding.json)

Engram 修复后，协调候选实际推进到低比率稀疏注意力的 token-to-request 映射，再因填充长度导致重复展开失败。现已让真实块维持原请求号、填充尾部沿用 ragged verify 的空槽 0，保留生产者非填充数检查。固定镜像 CPU 重现旧失败并验证三种填充和三种非法形状。两份补丁仅在当前重跑中挂载。 [稀疏注意力修复回执](sglang-dp-sparse-verify-padding.json)

同时加载两处 padding 修复后，开启 DP 协调的无设备 profiler 诊断完成 32/32 条。目标 DP 在全局 Extend 下的本地 Idle 由 50 次降至 0，新增 31 次同目标连续 Decode。目标请求结束从 162.970 秒降至 120.168 秒。整批客户端墙时由 302.791 秒变为 303.406 秒。按实际 RID 关联路由后，两轮各 DP 均为 8 条，批末尾由 DP3 移到 DP2。候选最长尾在首内容后又耗时 143.663 秒。两轮 32 条渲染文本摘要均不一致，基准之间已观测到明显差异。以上为诊断收发边界。 [同负载配对回执](sglang-dp-coordination-retry-result.json) · [整批尾部复算](summarize_sglang_wave_critical_tail.py)

第 1 个 8192-token Prefill chunk 已实测，目标 TP4 在 native step 381。按成员、主机发射、设备 flow 和 CSV 身份核验到 5341 个设备活动，去除重叠后的总覆盖为 623.323 ms。精确同名活动以 DispatchFFNCombine 和 SparseFlashMla 的覆盖较大，分别为 98.497 ms 和 68.410 ms。该单 rank 的 profiler 停止本身耗时约 519 ms，不能直接用带 profiler 的请求衡量端到端收益。整个诊断通过原 32/32 条请求并验证了 32 份输出摘要。第 32 个 chunk 已接续。 [首段设备实测与原件摘要](sglang-256k-first-prefill-device-window.json) · [区间复算](summarize_sglang_prefill_device_coverage.py)

已准备同一 256K 诊断负载的第 1 和第 32 个 Prefill chunk 的独立设备采样。只对目标 DP 的 TP 首卡采一轮，用 scheduler native step、worker marker、`torch_to_npu` flow 与内核 CSV 建立归属。匹配规则、原 P/D marker 和部署参数均已核对。备用节点的下一批模式诊断因整机等待超时退出且未启动服务，接续队列已部署。DeepInfer 容量检查结束后，待卡位和 HBM 满足原条件，再补跑主机诊断与两次设备采样。[采样入口](queue_sglang_prefill_device_windows.sh) [前置回执](sglang-mixed-prefill-device-profile-preflight.json)

主节点 SGLang 正式队列若因未取得整机资源到期，观测队列只读检查设备进程和 16 路 HBM，不在等待时持锁。确认整机恢复后再走原发布、整机锁与四档校验入口。真实服务或测试失败仍保留结果供诊断。[资源恢复接续](queue_sglang_formal_on_resource_recovery.sh)

主节点的 DeepInfer 96.4% 正式尝试也因整机申请超时在启动前退出。接续入口沿用相同内存预算、权重、运行包和四档负载，先只读核对整机空闲和 HBM，再走原共享锁。CPU 夹具核对了启动前锁竞争的重试，以及服务启动后保留失败终态的行为。[DeepInfer 整机接续](queue_deepinfer_graph_headroom.sh)

已有 256K 目标请求的输出 ID 变化窗口为 143.619 秒，其中 152 轮的下一批提交超出目标请求的追踪范围，等待区间并集为 127.739 秒。这组轮次进入结果处理后的主机耗时中位数为 0.365 ms。下一轮诊断在提交下一批前，按同一结果对象查询已记录的 NPU 拷贝事件，并保存查询耗时。CPU 夹具已验证结果对象关联及有记录、未记录和错误事件的处理。实测就绪比例仍待设备资源。[原件复算](sglang-256k-decode-publication-wait.json) [复算入口](analyze_sglang_decode_publication_wait.py) [设备就绪观测](sglang-following-copy-ready-trace.patch)

新版 copy-ready 诊断已完成原 256K/1024 C16 的全部 32 条请求。目标四个 TP rank 的 217 轮 Decode 都在下一批提交前读到上一结果拷贝仍未完成。以 rank 4 为例，174 个目标间隔对应全局 Extend，下一批本地为 Idle 的 78 次回收等待中位 793.7 ms，本地 Prefill 的 96 次为 859.6 ms，下一批的主机调用分别占其中约 786.1 ms 和 848.6 ms。已核对当前镜像的 DP 投票与协调分支，下一轮设备采样验证全局与本地负载的关系。等待区间内具体设备归因及协调开关成效仍待验证。 [完整诊断原件索引](sglang-256k-copy-ready-measured.json) · [分组与后续验证](sglang-256k-copy-ready-findings.json)

只用已有 256K 轨迹的四个 TP rank 复核 native step。目标仍有下一轮的 279 次 Decode 中，128 次下一轮紧邻提交，151 次中间恰有一轮其他提交。四张卡各自的中位回收等待分别约为 62 ms 和 856 ms。对 rank 4，后一组的目标下一次提交在旧结果回收入场之后，中位相差 16.6 ms。后续按同一个 native step 先读上一结果的就绪状态，再核对中间批的本地模式、全局 Extend 与主机耗时，决定是否验证提前发布。现有数据只覆盖单请求和一个 DP，实测端到端收益待取得。[四 rank 复算](sglang-256k-decode-following-submissions.json) · [审计脚本](audit_sglang_decode_following_submissions.py)

另一台 910C 已经由受信的节点间 SSH 传输完成诊断预置。原镜像、六份模型控制文件、128K 与 256K 输入、两套 trace collector 摘要均通过核对。首个只读快照显示七张物理卡空闲，观察入口持续检查整机卡位和 HBM。保留现有诊断的执行归属，待确认设备条件后决定接续节点。[备用节点回执](sglang-diagnostic-standby-receipt.json) · [预置入口](prepare_sglang_diagnostic_standby.sh) · [只读观察](watch_sglang_diagnostic_standby.sh)

另一台候选 910C 的历史故障发生在 W8A8 MoE 权重分配阶段。当时尽管进程列表为空，启动前单路 HBM 占用最高 55339 MiB。最新已按整机 HBM 条件复核并更新 copy-ready collector，后续卡位重新被占用，未启动诊断。真实 GNU tar 夹具还复现了备用双层包入口的多余参数，已修复并用完整入口验证三份外层助手继续有效。 后续的 copy-ready 诊断由已预置候选的常驻队列接续，按整机快照和现有双锁申请。[备用节点复核](sglang-diagnostic-peer-lease-recheck.json)

核对两处诊断日志时发现，旧卡位助手缺少整机就绪判断函数，备用节点的内层归档还覆盖了更新的启动脚本。已恢复现行助手与启动脚本，接续原等待任务。预置入口保留外层三份现行助手，队列在等待前校验所需函数，缺失时记录退出 66。固定 SGLang 镜像中，单卡 NPU Event 采样已实测读到未登记、已登记待完成和完成三种状态。真实 256K 调度采样仍待整机。[接续回执](sglang-diagnostic-standby-receipt.json) · [单卡探针](probe_sglang_a3_copy_ready.py) · [诊断回执](sglang-256k-decode-publication-wait.json)


## xLLM 四提案实机启动与草稿层读取

固定 910C ARM64/CANN 9.3.0 开发镜像、1017 W8A8 权重索引和 142 份模型分片已核对。候选转移后校验 6642 个文件，8 张物理卡、16 个逻辑设备在原双锁入口启动。首轮在 rank 0 的 DSpark 草稿初始化退出。实际配置有 `text_config.num_nextn_predict_layers=3`，V4.1 元数据装载没有填入该项。DSpark 适配器沿用 `ModelArgs` 默认值 0，触发检查。

修复仅在 V4.1 草稿适配器按 checkpoint 读草稿层数，并填入原属性。第一次重链因参数候选类型重载不明确而退出，显式指定候选字段容器后，eager 和 ACL 均通过同镜像原生链接及 CPU 入口检查。修订版已接入设备复验队列。目标节点的 8 份冻结数据与 ARM64 AISBench 镜像已核对。ACL 入口要实际返回 16 token、每轮提出四个 token 且 16 个 rank 均触发图重放，才进入四档测量。[草稿层数补丁](xllm-v41-dspark-checkpoint-draft-layers.patch) · [首轮失败和重链回执](xllm-v41-dspark-draft-layer-relink.json) · [打包](export_xllm_v41_candidate.sh) · [收包校验](verify_xllm_v41_candidate_payload.sh)


原草稿层修复后的真实启动成功识别 3 层和 128-token KV 页。下一处失败来自 Markov 投影。实际权重两份 header 均为 `[129280, 256]`，Python 根据 C++ 参数分配了 `[129280, 0]`。当前补丁沿用统一草稿配置，把 `text_config.dspark_markov_rank` 读入现有 ModelArgs 的 Markov 维度，并显式拒绝无有效维度的 V4.1 草稿。原始 checkpoint 的三层、捕获层、Markov 矩阵与主模型投影已从 safetensors header 复核。修复后 eager、ACL 均通过原生重链，两份设备包含 6642、6655 个文件，已按摘要校验。生成和正式计分待测。[Markov 绑定补丁](xllm-v41-dspark-markov-rank.patch) · [实机与编译回执](xllm-v41-dspark-markov-rank-receipt.json) · [真实权重 header 核对](audit_xllm_v41_draft_checkpoint.py)

vLLM 固定镜像和复现运行配置已准备在同一台备用 910C 上，启动检查通过 305 项资产、六份模型控制文件和八份输入。等待 xLLM ACL 的四档全部合格，再在同机串行复测 vLLM。入口核对实际计分引擎 SHA、四档输入输出、冷前缀和稳态条件。[同机预置回执](vllm032rc1-xllm-same-node-preflight.json) · [串行队列](queue_vllm_peer_reference_after_xllm.sh)


Markov 修复版已经越过此前的权重形状错误。KV 初始化读到 SWA、C1、C2 三组，随即触发 V4 型 C4/C128 完整前缀恢复检查。分配器把可缓存的 SWA 误判为完整历史锚点。修正后，只有具备前缀恢复能力的非滑窗分组才满足条件，否则沿用无前缀复用路径。SWA 与 C1/C2 的 KV 分配照常，冷前缀计分仍要求复核实际零命中。七个 C++ 判断用例通过，两个引擎完成原生重链与接收核对。V4.1 温态前缀恢复仍待验证。[补丁](xllm-grouped-prefix-requires-history-anchor.patch) · [实际启动与重链](xllm-v41-grouped-swa-prefix-anchor-receipt.json)

DeepInfer 双侧 5400 秒的 256K 正式轮继续执行。SQLite 中间核对得到 14 条 262144→1024，其中两条用量完整且单请求超过旧 1200 秒上限，最长 1378.28 秒。[真实中间回执](deepinfer-pr285-256k-extended-deadline-intermediate.json)

SGLang mixed chunk 入口会先核对固定镜像的服务器解析配置。混合开关生效、chunk 大小为正且算法为 DSPark，才进入测量。将三项保存为可公开的精简回执。[解析验证契约](sglang-256k-mixed-chunk-resolved-gate.json)


后续实机确认目标管理器沿无前缀复用路径初始化成功，草稿的三层全是 SWA，仍触发旧检查。前一轮的用例未使用实际的分组准入谓词。实际谓词已经排除滑窗，因此旧分支仍跳过全是滑窗的分组。此次判断覆盖任何非空分组，没有可恢复的历史分区即沿用无复用路径。普通 KV 分配路径继续使用原判断。按实际谓词的七项 C++ 用例、原生重链和收包校验已通过，修正版 eager 已起容器。[补丁](xllm-disable-prefix-for-unanchored-grouped-cache.patch) · [实机反例与修正](xllm-v41-swa-only-draft-prefix-receipt.json)

DeepInfer 256K 双侧 5400 秒完成 16 条预热与 32 条 262144→1024 正式请求。无编译活动，SQLite 独立复算正式墙钟 1838.8189 秒，四条单请求超过旧 1200 秒上限，最长 1818.3509 秒。输出 17.8201 token/s，平均/P99 TTFT 为 339.0687/677.1394 秒，平均/P99 TPOT 为 535.6/1220.8 ms/token。原配方四档齐全，分别达到同机 vLLM 输出吞吐的 18.46%、20.15%、24.80% 和 26.99%。256K 已有约 547.87 秒平均耗时发生在首 token 之后。若这段时间保持不变，即使首 token 等待归零，C16 的条件吞吐上限也约为 29.91 token/s。当前方向仍优先验证实际 Decode 投影和 MoE。[正式回执](deepinfer-pr285-formal-256k-qualified.json) · [同机四档比较](deepinfer-pr285-vllm-standalone-four-tiers.json)

SGLang 256K mixed chunk 在仅 Engram 基准上完成模型就绪，服务器解析的混合调度为真，chunk 大小 8192，算法为 DSPark。正式性能仍待采集。[运行配置回执](sglang-256k-mixed-chunk-resolved-gate.json)


纯 SWA 修复后的 xLLM eager 实机通过模型就绪检查。第一条短生成触发分组草稿的空 DP 行数校验。DP0、2、3 的 12 个 rank 实际执行 4 行，通用 Python 传输层却把这些空组登记为目标验证宽度 5，活动 DP1 记录 4。修正只在 V4.1 DSpark 分组草稿路径将零计数填为实际草稿宽度，保留原始准入计数。固定实际源码的 CPU 用例通过，设备重验待测。[补丁与真实失败回执](xllm-v41-dspark-dp-draft-width-receipt.json) · [补丁](xllm-v41-dspark-grouped-dp-draft-width.patch)

DeepInfer 256K 正式窗口中，四个 DP 驱动进程的设备前向事件均值为 1.192–1.196 秒，包含 Prefill 和 Decode。32K 原配方同类事件约为 0.393 秒。已有记录无法单独归因到 Decode 图内算子。独立单卡沿原 W8A8 Wq_b 与 BF16 Wo_a 路径比较 64 头投影与四路 16 头分片。5 行和 20 行均逐值一致，20 行两个算子合计中位由 0.0996 变为 0.0993 ms。测试覆盖两项投影本身，设备间通信、Wo_b 和整层前向仍需实测。下一项真机诊断侧重模型前向和 MoE。[256K 实际计时](deepinfer-pr285-cold-256k-host-decode-attribution.json) · [设备投影回执](deepinfer-pr285-decode-projection-shards-device.json) · [投影探针](probe_deepinfer_decode_projection_shards.py)


四提案 xLLM eager 已完成 16 token 短生成，9 轮提出 36 个 token、接受 6 个。ACL 同机也完成 16 token，10 轮提出 40 个、接受 5 个，16 个 rank 有目标图重放。两者对同一算术提示都包含预期数字，文本摘要不同，整体质量仍需验证。ACL 随后 32K C16 预热中四个 rank 在 W8A8 分组 MoE 分配 3.38 GiB 临时结果时退出，设备剩余约 2.29–2.60 GiB。V4.1 路由专家现在按最多 8192 个 token 行切片，维持原 token 预算、权重、拓扑和归约顺序。真实源码夹具覆盖整块、余块、短请求与其他模型路径。新包保留旧 Python 文件、复用同一引擎，并将实际模型文件哈希写入测量范围。遇到编译活动且原轮已验证零前缀命中时，当前 xLLM 最多重试一次，并移走原轮计时和结果。[eager 回执](xllm-v41-dspark-four-proposal-eager-success.json) · [ACL 回执与显存失败](xllm-v41-dspark-acl-smoke-and-32k-moe-oom.json) · [分块补丁](xllm-v41-grouped-moe-prefill-tiles.patch)

SGLang 256K 混合调度对照的启动参数除运行目录、容器名和唯一新增开关外完全相等。保留仅 Engram 的 111.4364 token/s，启用 mixed chunk 的完整稳态复测为 71.4233 token/s，下降 35.91%。平均 TTFT 55.6180→77.2397 秒，平均 TPOT 87.0→141.4 ms/token。客户端同时存在等待首 token 和流式输出的时段增加 166.48 秒。两组各一轮。下一对照仅启用有界 Prefill 延迟，在存在不齐的 DP 上等待下一次 Prefill 准入，保留 DSPark 与分离轮次。当前可计算的融合下限和具体时间预算见对照契约。[mixed 正式回执](sglang-256k-engram-only-mixed-chunk-audited.json) · [下一项启动核对](sglang-256k-engram-only-prefill-delayer-launch.json) · [验收下限](single-node-contract.md)

DeepInfer Decode 分项设备诊断先行。head32 原队列在起服务前因缺少计分文件退出，已替换为绑定相应入口和计分脚本的独立运行包，在 Decode 完成后接续。[恢复前提及校验](deepinfer-head32-staged-retry.json)


8192 行 MoE 版通过 ACL 短生成并进入 32K 预热。之前 3.38 GiB 的 gate/up 分配点已越过，随后第二次 W8A8 分组 GEMM 在申请 30 MiB 时退出，PyTorch 活跃占用约 56.51 GiB。缩为 4096 行，并在最后使用后释放 gate 输入、logits、展开 BF16 隐状态和 gate/up 结果。保留 C16、token 预算、MoE 路由和归约顺序。新容器已启动，预热结果待验证。独立 CANN 9.3 单卡数值检查覆盖混合路由、全远端、一片全远端、末尾余片，四组逐值相等。数值样例覆盖算子输入输出，同模型聚合质量待验。[本轮显存与修复](xllm-v41-moe-workspace-lifetime-32k-retry.json) · [补丁](xllm-v41-moe-prefill-workspace-lifetime.patch) · [原生数值探针](xllm-v41-grouped-moe-tile-native-numeric.json)

DeepInfer 的 32K C16 诊断 32 条全部合格，计分范围显式标记为诊断。四个驱动 rank 的 5/10/15/20 行 Decode 图前向事件加权均值为 53.808/56.209/59.445/60.783 ms。同一批记录的 64 个 Prefill 前向事件均值为 7471.85 ms。此区间用于选择长 Prefill 和交错调度的干预，图内层级耗时仍未知。head32 候选已以已核对的补丁起容器。[Decode/Prefill 分项](deepinfer-pr285-cold-32k-decode-graph-split.json)

进一步的 BF16 显式索引单卡实验将索引顺序和重复分开。新样例的排序且无重复 512 行形状出现约 0.2934 的原生最大绝对误差，Triton 约 0.000244。同集合置换在两种长度下均失配。此前通过的排序样例仍保留，不能把排序及无重复作为此版本部署的充分条件。[反例和复现探针](deepinfer-pr285-prefill-index-order-isolated-device.json) · [索引实验](probe_deepinfer_prefill_index_order.py)

### xLLM 索引器的 FP4 临时显存

MoE 每块 4096 行的版本通过短请求检查，随后在 32K/C16 预热触发 FP4 索引查询的舍入临时分配，两 rank 各申请 258 MiB 后退出。沿头维保留原量化组，仅对前导行分块。固定镜像的 ARM64 CPU 对照覆盖 BF16、FP32、非连续输入和尾块，四组逐值一致。原生引擎指纹一致，候选已通过现有双锁起 910C 容器，正式预热及成绩待验证。[补丁](xllm-v41-fp4-indexer-qdq-tiles.patch) · [算术对照入口](probe_xllm_fp4_qdq_tiles.py) · [候选及失败回执](xllm-v41-fp4-indexer-qdq-tile-receipt.json)

### DeepInfer 冷 32K 头分块与输出配对

在 PR #285 的冷 32K/C16 配方上，单次归一化和 32 头分块联合版跑完 16 条预热与 32 条计分，计分期无新增编译。输出吞吐 68.1311→116.7942 token/s（+71.43%），平均 TTFT 64.182→31.233 秒，平均 TPOT 162.5→102.4 ms/token。同机 vLLM 为 369.0704 token/s。当前仅有一批该候选的正式运行。

按相同原始输入配对，单次归一化与联合版各有 0/32 条渲染文本一致。两个同源参考批次各为 13/32 和 15/32，一批带设备计时，另一批受编译影响。语义质量未评估，保留联合版本的性能观察。已准备继续使用原在线归一化、只改 32 头分块的补丁，目标设备尚未验证。[正式计分](deepinfer-pr285-prefill-head32-cold-32k-qualified.json) · [配对回执](deepinfer-pr285-head32-32k-output-pairing.json) · [单变量补丁](deepinfer-prefill-online-head32.patch)

YoCo compact 保留 512 行的 32K 诊断排在 SGLang Prefill delay 之后。它会改变消费者滑窗可见范围，按诊断口径记录，生成质量待评估。[诊断队列](deepinfer-pr285-yoco-compact-512-queue.json)

### xLLM 长 Prefill 的 mHC 显存

加 FP4 分块的版本在 32K/C16 真预热的下一处失败为 mHC。两个 rank 在 `hc_mixes` 的全行 FP32 平方申请 1.25 GiB 时退出。分块版每次保留 512 个独立 token 的临时输入。按 4×5120 元素和 FP32 计算，每个切片 40 MiB。混合系数归一化继续使用原公式，短请求沿用原调用范围。

固定 CANN 9.3.0 镜像上，ARM64 CPU 和 910C 单卡各完成五组算术对照。单卡系数最大绝对差为 1.669×10⁻⁶，使用同一系数计算的 `hc_pre` 输出逐值一致。候选复用原生引擎，已在 910C 起容器，同口径预热和计分待验证。[补丁](xllm-v41-hc-workspace-tiles.patch) · [数值检查](probe_xllm_v41_hc_workspace_tiles.py) · [回执](xllm-v41-hc-workspace-tile-receipt.json)

### SGLang 256K Prefill delay 与分页分配编译

仅 Engram 的 256K 配置上启用 Prefill delay。冷 256K/C16 第三次计分完成 32 条并通过无编译检查，输出吞吐 111.4364→105.9905 token/s，平均 TTFT 55.62→61.65 秒，平均/P99 TPOT 87.0/172.4→77.7/135.7 ms/token。以吞吐选型时保留仅 Engram。暂未复测轮间波动。

前两次计分各产生 2 组 `alloc_extend_kernel` 新二进制及元数据，按协议排除。补丁改为按实际完整页数循环，保留原调用签名。固定镜像下单张 910C 页索引逐值相等，只改 token 预算时额外二进制由 1 个降至 0 个。同口径挂载复验已排队。上游文件为 CRLF，对原镜像源码应用补丁时令 Git 保留 CRLF 并使用 `-c core.whitespace=cr-at-eol`。[正式结果与编译复核](sglang-256k-prefill-delay-allocator-receipt.json) · [补丁](sglang-a3-allocator-dynamic-loop.patch) · [单卡检查](probe_sglang_a3_allocator_dynamic_loop.py) · [整机复验入口](queue_sglang_prefill_delay_allocator.sh)

已核对 SGLang 运行时启用的 A3 兼容后端及其源文件指纹。现有 CUDA Decoder bounded replay 依赖独立的尾段元数据切换，A3 自定义类当前只提供全行源写入入口。A3 移植需重新验证索引、SWA 元数据及连续 8192 行的 QLI 分行快路，暂未开启。[实际运行版源码检查](sglang-a3-replay-tail-source-contract.json)

### xLLM 共有专家的 SwiGLU 工作区

mHC 分块后的 32K/C16 预热进入共有专家路径，两个 rank 在 FP32 SwiGLU clamp 处申请 290 MiB 失败。候选只给带 clamp 的分支增加前导行分块，保留 FP32 算术和原输出 dtype。固定镜像 ARM64 CPU 的四组对照逐值一致，涵盖 BF16、FP32、尾块和非连续输入。同机整机复验已由双锁入口接续，设备端长负载待验证。[补丁](xllm-v41-shared-swiglu-workspace-tiles.patch) · [逐值检查](probe_xllm_v41_shared_swiglu_tiles.py) · [退出与数值回执](xllm-v41-shared-swiglu-workspace-receipt.json)

### xLLM 共有专家原生 BF16 SwiGLU

固定 CANN 9.3.0 镜像及 910C 单卡上，复用已有 `npu_clipped_swiglu`。8192×4608 BF16 输入的单算子中位耗时从 Torch 分块版 2.417 ms 降到 0.102 ms，额外分配均约 52 MiB，原始非分块版为 1.050 ms 和约 288 MiB。数值检查覆盖 783360 个有限边界配对，逐值相等，65281 处有符号零位型不同。实际入口覆盖 5 到 32768 行，包含非连续和其它截断值的保留路径，六组下游动态 INT8 和 scale 也逐值相等。候选包已核对，原有 Torch 分块整机轮继续，端到端收益待测。[回执](xllm-v41-shared-swiglu-native-bf16-receipt.json) · [补丁](xllm-v41-shared-swiglu-native-bf16.patch) · [性能探针](probe_xllm_native_swiglu.py) · [边界配对](probe_xllm_swiglu_boundaries.py) · [入口和量化探针](probe_xllm_swiglu_dispatch.py)

### xLLM CSA2 稠密 Prefill 的分数缓冲

32K/C16 预热越过共有专家，随后两 rank 在 CSA2 生成概率时申请 516 MiB 失败。仅当原查询分块超过 128 MiB 的 FP32 分数预算时缩小块，分数缓冲原位转为概率。ACLGraph 保留原路径。16 头、33024 key 的单卡样例中，257 行的最大 BF16 绝对差为 0.0009766，PyTorch 峰值额外分配从约 1552 MiB 降到 197 MiB。单次设备事件 9.46→6.60 ms，未单独复测波动。候选一并启用已验证的 BF16 SwiGLU，已进双锁队列，正式端到端待测。[补丁](xllm-v41-csa2-prefill-score-workspace.patch) · [真实回执](xllm-v41-csa2-prefill-score-workspace-receipt.json) · [单卡验证](probe_xllm_csa2_budget.py)

### DeepInfer 在线归一化的 32 头分块

保留原在线 softmax，只调整 QK 和 PV 的头分块。固定 910C 镜像上，三个正确性样例和两个计时样例的 BF16 输出与原版逐值一致。64 头、640 TopK 时，512／2048 行算子中位分别从 20.40／80.34 ms 降至 10.36／40.46 ms。冷 32K 整机对照等同期 SGLang 释放设备，输出质量和正式吞吐待测。[设备回执](deepinfer-pr285-online-softmax-head32-device.json) · [源码补丁](deepinfer-prefill-online-head32.patch) · [整机入口](run_deepinfer_pr285_single.sh) · [队列入口](queue_deepinfer_prefill_candidate.sh)

YoCo compact 保留 512 行的诊断计分窗口有 32 个成功请求，输出吞吐 65.02 token/s，原配方为 68.13。预热出现 192 个编译产物变化，整轮退出 1，当前未纳入正式基线，保留诊断边界。[诊断回执](deepinfer-pr285-yoco-compact-512-diagnostic-32k.json)

### xLLM 长上下文只读取选中的 BF16 KV

保留短档有界稠密实现。在压缩 key 至少 65536、普通长 Prefill 且 KV 为 BF16 时，按绝对位置合并 SWA 和压缩索引，去重后再做 BF16 gather，避免转换整个长 KV。单卡 512 query 在 C1／C2 的 65536 key 档约 256→36 ms。256K 对应的 C1／C2 分别约 1764→36 和 505→36 ms。六组最大 BF16 绝对差 0.00024414。16640 key 负对照为 8.19 对 36.04 ms。已核对候选包，整机吞吐待测。[配对回执](xllm-v41-csa2-selected-bf16-long-device.json) · [补丁](xllm-v41-csa2-prefill-selected-bf16.patch) · [设备入口](probe_xllm_csa2_selected_bf16.py)

### SGLang 分页修复的 256K 无编译回执

同一 Prefill delay 配方，实际容器挂载新分页分配器。一次有编译预热后，接受 16 条稳态预热，首批 32 条正式计分无新增编译并全部成功。原分配器有两轮受编译影响的正式尝试，之后为 105.9905 token/s。修复版为 104.9387 token/s，单次差约 −0.99%，无独立波动估计。以吞吐选型继续保留仅 Engram 的 111.4364 token/s。[正式回执](sglang-256k-prefill-delay-allocator-validated.json)

### xLLM 共有专家按行计算并复用输出

有界 CSA2 越过上一处失败后，32K/C16 在共有专家下投影申请 322 MiB 时退出。W8A8、MoE TP1 与 EP 启用时，新的 Prefill 路径先归约路由输出，再把每至多 4096 行的共有专家结果直接加回。单卡对照使用实际 W8A8 GEMM 与本地 EP 回放，4097 和 8705 行的 BF16 输出逐值相等。8705 行峰值额外分配从约 170 MiB 降到 89 MiB，单次设备计时 2.10→2.27 ms。多卡通信与四档仍待复验。[补丁](xllm-v41-shared-expert-stream.patch) · [单卡入口](probe_xllm_shared_expert_stream.py) · [回执](xllm-v41-shared-expert-stream-receipt.json)

### DeepInfer 在线稀疏内核在 xLLM 镜像上的对照

使用 DeepInfer 原在线归一化和显式索引，在 xLLM 的固定镜像验证 16 头、512 维。输入索引去重并保留无效位。2048 query、131072 压缩 key 样例中的中位设备时间约 49.28 ms，配对有界稠密对照为 2069.75 ms。选中 BF16 gather 的同形状独立批为 143.98 ms。以短 16640 key 为负对照时，有界稠密仍更快。仅完成真实单卡合成探针，暂未切入整机。按回执的 DeepInfer 版本和相对路径准备原件，使用现有选中 KV 探针的计时入口。[单卡回执](xllm-deepinfer-online-sparse-donor-device.json) · [迁移探针](probe_xllm_deepinfer_sparse_donor.py)

### DeepInfer 在线 softmax head32 的冷 32K 整机对照

保持原归一化，仅改 QK/PV 的头分块。同一台 910C 上冷 32K/C16 和 1024 输出，16 条预热及 32 条正式均无新增编译。吞吐 68.1311→94.7894 token/s，约 +39.13%。平均/P99 TTFT 为 42.04/88.10 秒，平均/P99 TPOT 为 121.5/261.0 ms/token。同机 vLLM 为 369.0704 token/s。相同输入配对中 9/32 条渲染文本完全一致，共同前缀中位 253 字符。两组同源参考分别为 13/32 和 15/32，受诊断及编译条件影响。独立任务准确性待测。[正式计分及配对](deepinfer-pr285-online-softmax-head32-32k-validated.json)

### xLLM 长 Prefill 的 DeepInfer Triton 实现

在固定 xLLM CANN 9.3 镜像实际执行接入函数。8192 行、262144 压缩 key 的选中 BF16 Torch 路径为 574.74 ms，额外峰值约 188 MiB。DeepInfer 在线稀疏内核采用 1024 行分块时为 198.56 ms，额外峰值约 191 MiB。改用 2048 行只再少 1.59 ms，额外峰值升至约 251 MiB。四组最大 BF16 绝对差 0.00024414，覆盖重复候选、无效位、无 sink 和尾块。当前补丁为长档可选入口，默认关闭，整机结果待验证。[补丁](xllm-csa2-triton-donor-integration.patch) · [设备回执](xllm-csa2-triton-donor-integrated-device.json) · [探针](probe_xllm_csa2_triton_integration.py)

### xLLM 索引器按行限制分数工作区

整机 32K 通过共有专家下投影后，在索引器乘权重处申请 770 MiB 失败。新版让 FP32 分数块不超过 128 MiB，并跨层保存块索引。24640 key 实机样例额外显存峰值约 1564→179 MiB，分数、候选掩码和排序后 TopK 逐值相等。131073 key 的原 TopK 在一整行只有负无穷时出现 507035。空行改用有限占位、随后丢弃所有选择，长档样例的可见行和空行均已核对。基础分块版已启动整机，空行修复已作为后续独立候选。[设备与异常回执](xllm-v41-csa2-indexer-workspace-device.json) · [基础分块补丁](xllm-v41-csa2-indexer-workspace.patch) · [长档空行补丁](xllm-csa2-indexer-empty-long.patch) · [探针](probe_xllm_csa2_indexer_workspace.py)

SGLang 后续针对 256K 最后一段的真实 QLI 候选采样，统计每个 Cube tile 的候选块密度。该轮只回答是否存在可跳过的工作，候选结果与正式性能均待验证。[采样部署回执](sglang-256k-qli-candidate-geometry-queue.json)

### DeepInfer 在线 head32 的独立质量对照

以原版与在线 head32 两个容器运行同一组已知答案。真实 1017 tokenizer 的预检通过，16 条均为 32768 token，首 128 token 前缀各异。答案分布在四个指定位置，每条同时有一个近似名称的干扰项。保留原配方及 0.964 显存比例，分别记录提取结果和精确格式，无正式吞吐结论。当前原版服务已开始装载。[队列](queue_deepinfer_head32_quality.sh) · [质量入口](run_deepinfer_pr285_single.sh) · [探针](probe_deepinfer_head32_quality.py) · [预检回执](deepinfer-pr285-head32-needle-quality-queue.json)

### SGLang QLI 候选观测修正压缩比例

首个 256K 观测请求已到达候选生成路径，观察器只接受 C2，实际候选源为第 20 层 C1，触发请求退出。新版读取两种实际压缩比例，用独立记录保留未知形状。CPU 夹具覆盖 C1、C2 和异常形状的重复观测。重跑安排在质量两臂之后。[观察器](sglang_qli_candidate_work.py) · [失败与重跑记录](sglang-256k-qli-geometry-ratio-recovery.json)

### xLLM 预留 128 MiB 激活空间的整机复验

上一轮索引器版通过原 770 MiB 位置，随后路由专家融合反量化 SwiGLU 申请 56 MiB 时失败。相邻采样中自有进程从 16 降到 15，外来进程为零。已发起同时含长 TopK 空行保护的 KV 预留候选，上限 6→5.875 GiB。按原页形状和实现预算保守估算，每 DP 组仍可覆盖 5 条 256K 加 1024 输出及提案行。启动入口在实际 16-rank 日志检查 C1/C2 页容量，当前仍待空闲整机、实际容量和正式成绩。[启动补丁](xllm-cache-headroom-128m.patch) · [容量与分配回执](xllm-v41-cache-headroom-128m-queue.json)

### xLLM 复用候选时只计算选中的索引评分

保留候选源和因果边界，消费者按原始块号排序，再只计算这些块的 QK 得分。4096 key 的 ARM64 对照与有界稠密的有效 TopK 集合逐值相等，覆盖空行及并列分数。两次单卡队列在设备门禁等待期内未取得设备。当前可选入口保持关闭，NPU 结果待验。[补丁](xllm-csa2-selected-indexer.patch) · [回执](xllm-selected-indexer-cpu-and-device-queue.json) · [CPU 对照](probe_xllm_csa2_selected_indexer_cpu.py) · [NPU 对照](probe_xllm_csa2_selected_indexer.py)

### DeepInfer 质量对照按 1017 官方 Chat 编码重测

原始补全文本方式下，原版在 16 条已知答案上为 0/16，这组结果无法区分头分块的影响。重测使用官方单轮 Chat 编码，两臂使用相同的短阳性对照和 16 条长检索输入，生成上限为 64。实际 tokenizer 再次核对每条长输入为 32768 token，位置、前缀及角色标记均符合构造。重跑已排在 SGLang QLI 诊断之后，未取得新质量结论。[官方编码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/encoding/README.md) · [重测证据](deepinfer-head32-quality-chat-retest-queue.json) · [探针](probe_deepinfer_head32_quality.py)

### xLLM 长索引器的设备对照与显存预留容量

5.875 GiB 候选的实际 16 个 rank 均为每组 1353472 token，较五条最长档请求的预算多 37612 token。短请求已通过，冷 32K/C16 预热进行中。[实际容量](xllm-v41-cache-headroom-128m-capacity-device.json)

长候选重索引首次取得 910C 单卡实测。在 256 query 行上，65536／131072／262144 压缩 key 的有界稠密对照约为 2344／4674／9332 ms，选中候选均约 100 ms。三组有效 TopK 集合逐值一致。长档候选已装包，未切换当前整机运行，暂无端到端吞吐结论。[实机对照](xllm-selected-indexer-long-device.json)

裸补全方式的 DeepInfer 两臂各返回 16 条输出，均未答中已知代码。保留该轮边界，官方 Chat 编码的配对对照仍在等待上一诊断。[原两臂回执](deepinfer-head32-unformatted-quality-pair-diagnostic.json)

### xLLM 候选索引器启用下限验证到 16384 key

同一实机再按 16384／24640／32768／49152 个压缩 key 对照 256 行。选中候选的中位均约 101 ms，有界稠密分别约 594／890／1176／1770 ms。四组均得到相同有效 TopK 集合，额外峰值约 58 MiB。独立候选包把 opt-in 生效下限降至 16384，现有整机仍用原候选，未验证该改动对服务吞吐的影响。[设备回执](xllm-selected-indexer-16k-threshold-device.json) · [下限补丁](xllm-csa2-selected-indexer-min-16k.patch) · [可指定 key 长度的探针](probe_xllm_csa2_selected_indexer.py)

### xLLM 路由专家分块减少峰值显存

5.875 GiB KV 上限版通过了 16 个 rank 的实际页容量检查，32K/C16 预热仍在路由专家融合反量化 SwiGLU 申请 56 MiB 时退出。路由专家分块从 4096 调为 2048 行。在 910C 原生 W8A8 单卡、4097 行的两种路由条件下，输出逐值一致，额外显存峰值约从 606 MiB 降到 323 MiB。均匀和集中路由分别多用约 0.67 和 0.18 ms。整机新候选同时启用 16384 key 起的选中索引器，已通过同一容量检查及短请求，冷 32K/C16 尚在预热。[设备和整机回执](xllm-v41-routed-expert-2048-device.json) · [源码补丁](xllm-v41-routed-expert-2048.patch) · [单卡探针](probe_xllm_routed_gemm_2048.py)

### SGLang 256K 实际候选分布与索引压紧开销

256K、1024 输出、C16 的 C1 诊断在四个 attention TP leader 取得 2048 行样本。合计 256000 个逻辑 tile 中有 127 个为空。对每四行查询取候选块并集后，估算每组剩下 16.17%～16.63% 的 key 行。这是实际候选分布的估算，尚未测得设备或服务提速。[实际候选分布](sglang-256k-qli-c1-candidate-geometry-measured.json)

单卡合成测试逐行核对了原始块号及掩码。排序方案耗时约 556 ms。位图方案各分块约需 141～143 ms，换用原生 scatter 写位图后仍需约 133 ms，其中打包写回占约 118 ms。旧四层复用调用的独立诊断约 98 ms，当前原型未接入服务。CPU INT8 评分的严格逐值检查出现最高 3.58e-7 的差异，测试在有序 TopK 检查前退出。[设备分段回执](sglang-qli-compact-bitmap-device.json) · [分段测量](profile_sglang_qli_bitmap.py) · [INT8 评分探针](probe_sglang_qli_compacted_score_cpu.py)

### xLLM DP 收集与专家计算按窗口执行

路由专家 2048 行组合在 32K/C16 预热中退出 1。rank 8 和 10 在 `all_gather_variable` 的不等长填充收集缓冲申请 322 MiB，剩余分别为约 279、282 MiB。候选在每个 DP rank 最多收集 1024 行后完成路由专家、规约和本地行写回。DP4、5120 hidden、BF16 时，单个填充收集缓冲上限为 40 MiB，其他工作区另计。固定 Arm64 镜像的 CPU 入口通过五组模拟收集对照。设备整机已启动，正式结果待压测。[失败堆栈与候选回执](xllm-v41-windowed-dp-moe-receipt.json) · [补丁](xllm-v41-windowed-dp-moe.patch) · [CPU 探针](probe_xllm_v41_windowed_dp_moe.py)

### SGLang INT8 评分与有序 TopK 独立比对

重跑保留 FP32 实际差异并单独核对 TopK。12 个查询共 15565 个有效评分，21 个 FP32 值有差异，最大绝对差 3.58e-7。FP64 累加参考评分与 FP32 有序 TopK 均通过各自的逐值检查，覆盖空行、并列分数和乱序物理页。位图编码后交给原生 masked-select 的新打包探针已准备，设备开销待测。[CPU 回执](sglang-qli-compact-int8-score-cpu.json) · [CPU 探针](probe_sglang_qli_compacted_score_cpu.py) · [设备探针](probe_sglang_qli_bitmap_csr.py)

### SGLang 原生 masked-select 设备对照

在 910C 固定 CANN 9.2.0 镜像中，原生 masked-select 对 2048 查询行、262144 key 的合成样本保留了 2614089 个按组排序的候选块和逐行掩码。准备阶段中位数为 15.03 ms，端到端探针墙钟为 15.17 ms。旧的独立打包探针约为 133 ms。本候选额外峰值约 324 MiB，仍需验证 paged KV 实际评分与服务显存余量。[设备回执](sglang-qli-bitmap-csr-device.json) · [探针](probe_sglang_qli_bitmap_csr.py)

xLLM 首个窗口版通过了真实页容量，但固定镜像的 `AttentionMetadataView` 缺少 `is_target_verify`，短请求退出 52。修正版先判断跨 DP 行数，再按运行时属性决定是否应用窗口。ACL 图路径沿用原行序；CPU 补测两组缺少该属性的模型输入，五组回归均通过，已重新提交 16-rank 设备验证。[兼容回执](xllm-v41-windowed-dp-moe-metadata-receipt.json) · [增量补丁](xllm-v41-windowed-dp-moe-metadata.patch)

### SGLang 原生 QLI 通过虚拟页消费压紧候选

候选路径把原 128 行 PA_BBND 存储以 view 重解释为 16 行页，保留物理存储与量化 scale。四行查询只访问候选页及保持末端因果边界需要的页。910C 上 2048 查询行、262144 key 的合成对照中，原生打分 24.77→9.14 ms，索引映射 5.99→1.67 ms，映射表准备约 11.81 ms。2048 行 TopK 集合完全一致，部分原生打分顺序不同，经过现有因果过滤和时间顺序排序后逐值一致。32 行短对照的准备开销更高，运行时候选限于单请求 TP4 的长 C1 prefill。前向内复用及候选生产者使缓存失效的 CPU 夹具已通过，真实模型和服务性能待验证。[设备回执](sglang-qli-virtual-pages-native-finalizer-device.json) · [模拟前向缓存](probe_qli_virtual_page_cache_cpu.py) · [入口补丁](sglang-qli-virtual-local.patch)

### xLLM 四提案短请求与正式队列

窗口版本修复运行时可选字段后，910C 真实容量及短生成通过，16 个 rank 都完成目标图重放，五轮验证提出 20 个 token。该轮启动器未收到正式 ACL 压测开关。以同一源码、引擎和经过校验的八份数据重新启动，已取得正式入口的冷 32K 预热命令，仍待第一组正式指标。[运行回执](xllm-v41-windowed-dp-moe-formal-rearm.json)

DeepInfer 原生 BF16 显式索引在 512 行、16384 key 的固定合成样本上重试了物理页顺序与批切分，18 个采样行的最大误差约 0.000346。该次复验未复现旧误差，原反例继续保留，实际服务保持原算子。[设备回执](deepinfer-prefill-native-layout-device.json) · [对照探针](probe_deepinfer_prefill_native_layout.py)

正式 32K 冷态预热的窗口收集修正版进入 Engram 门控，rank 8 和 10 均在申请 42 MiB 时失败，退出 1。下一轮沿用同一模型、KV 上限和正式数据，将既有 Engram 门控分块 512→256 行，实机运行目录已创建。[失败与接续回执](xllm-v41-engram-gate-256-formal-queue.json)

### 绑定 SGLang 服务级真实请求的虚拟页复验

从已通过四档的运行副本构造了独立诊断环境，四个 overlay 的摘要、解释器路径以及本地 QLI 和逐值校验开关均已核对。真实诊断固定 256K 输入、1024 输出、C16 和冻结的 32 条请求。每个报告记录实际 C1 候选逐值检查及页表复用计数。诊断等待 DeepInfer Chat 对照释放整机资源。[运行预检回执](sglang-qli-virtual-service-queue.json) · [诊断队列](virtual-service/queue_sglang_qli_virtual_service.sh)

### xLLM 通过紧凑 QuaRot 和原位查询 RoPE 降低显存需求

256 行 Engram 候选进入冷 32K/C16 的查询 RoPE，两个 rank 在拼接新查询时申请 226 MiB 失败。真实模型的 5120×5120 FP32 QuaRot 经核对由 160 个完全相同的 32×32 对角块组成。小块表示的驻留矩阵少约 100 MiB。固定 910C 单卡对实际张量的三种 Engram mask、草稿嵌入和共享输出头逐值一致，CPU Engram 夹具留有最大 0.00390625 的差异记录。[QuaRot 回执](xllm-v41-quarot-compact-and-rope-frontier.json) · [旋转补丁](xllm-v41-quarot-repeated-32.patch)

保留原 RoPE 数学运算，按行分块直接写回新的查询张量。910C 14464×16×512 合成对照逐值一致，额外峰值约 512→6.2 MiB，设备耗时 1.60→7.42 ms。另一个融合核在 FP32 角表产生了小差异，当前整机使用逐值一致的分块候选。紧凑 QuaRot 与查询 RoPE 的组合已用原四档入口正式提交。[RoPE 回执](xllm-v41-query-rope-inplace-device.json) · [模型入口补丁](xllm-v41-eager-query-rope-inplace.patch)

### xLLM 逆 RoPE 与分页解码候选

紧凑 QuaRot 和查询原位 RoPE 版通过短请求，正式冷 32K 预热随后在注意力输出的逆 RoPE 拼接申请 226 MiB 时退出。CSA2 后端返回新分配的输出，允许在 eager 分块中沿用原函数的逆向计算并直接写回。ARM64 CPU 的 513／1025／2051 行正向与逆向对照全部逐值一致。整机候选已提交，仍待冷态分数。[重启回执](xllm-v41-inverse-rope-formal-rearm.json) · [逆向补丁](xllm-v41-eager-inverse-rope.patch) · [对照](inverse-rope/probe_xllm_v41_inverse_rope.py)

旧 CSA2 的短 ACL 路径也会展开全部压缩 KV。候选仅读窗口和最终选中分页行，保持已有的重复列合并、committed padding 和 sink 计算。CPU 的 1／5／5 查询行夹具逐值一致，包括空上下文。设备及图重放仍待验证，当前整机采用旧解码路径。[候选与队列](xllm-v41-csa2-paged-decode-cpu-and-queue.json) · [补丁](xllm-v41-csa2-paged-decode.patch)

### DeepInfer 原生显式索引重复检查

同一固定 provider 的排序去重夹具复现 512 行与 2048 行误差。重复调用最大输出差达 0.463，原 Triton 在 CPU 参考样本上的误差小于 0.00025。导入顺序和绕过显式索引的有界密集分页试验已经准备，设备复验尚未完成。[重复对照回执](deepinfer-native-repeat-device.json) · [重复探针](probe_deepinfer_native_repeat.py)

### CSA2 分页解码通过 910C 图重放

ACL 合成夹具的页表、逻辑索引和上下文可在捕获后变化。五查询行和 131072 压缩 KV 位置的对照从 14.95 ms 降至 3.59 ms，额外峰值约 891→19.9 MiB，图重放 BF16 最大绝对差为 6.1e-5。32768 KV 的单行对照未提速，组合只对至少 131072 个压缩位置的图路径启用。独立整机包已装配，当前逆 RoPE 正式回合仍用原解码路径。[ACL 回执](xllm-v41-csa2-paged-decode-acl-device.json) · [长档补丁](xllm-v41-csa2-paged-long-decode.patch)

DeepInfer 在另一颗 910C 逻辑卡上用九次重复的两组子进程，未复现早先大误差。两进程是否导入 stock 模块都通过采样，这项差异无法解释已有反例。绕过原生显式索引的密集分页已找到 band 模式参数约束，修正后进入单卡队列。[对照回执](deepinfer-native-import-and-dense-band.json)

### DeepInfer 以密集分页替代显式索引 Prefill

在固定 910C provider 上按每条查询的选中 KV 构造 128 行页，用原生 band 注意力评分，然后合并 FP32 log-sum-exp 并计入一次真实 sink。2048 行、64 行分块的单设备合成对照从 80.21 ms 降至 19.17 ms，额外峰值约 453→349 MiB。512 行混合夹具含 250 行新路径，空行、变长和无效索引继续用原实现。回退行逐值相等，新路径 BF16 最大差 0.000488，LSE 最大差 9.54e-7。已把运行时入口接入合格配置的诊断模式，待已有整机队列释放后执行官方 Chat 与冷 32K/C16。结果仍需真实模型和正式四档确认。[设备与队列回执](deepinfer-packed-prefill-device-and-queue.json) · [入口补丁](deepinfer-v41-packed-prefill-entry.patch) · [整机队列](deepinfer-packed-service/queue_deepinfer_packed_prefill.sh)

### xLLM 在已拥有的 FFN 残差缓冲中执行 mHC 后处理

逆 RoPE 候选越过上一处，随后两台逻辑 rank 的 FFN mHC 后处理申请 642 MiB 时退出。仅 eager、同 dtype 且连续的本层新残差允许原位回写。原生计算分成 512 行小块，静态图和注意力的残差所有权保持原实现。CPU 所有权夹具包括空、短、尾行及不连续场景，五组通过；其底层计算用数学 stub。正式整机新一轮已起，实际内核和四档成绩待回执。[设备失败与队列](xllm-v41-eager-hc-post-reuse-queue.json) · [补丁](xllm-v41-hc-post-reuse.patch)

512 行原位 mHC 的 910C 单卡验证已完成。513、3073 和 16385 行均与同版原生核逐值一致，确认复用私有输入残差。16385 行、4 路、5120 宽的额外峰值约 657→36 MiB，设备耗时 1.92→5.35 ms。同一模型源码已通过整机短请求并进入冷态 32K 预热。[原生回执](xllm-v41-hc-post-reuse-device.json)

### 只在最长的图桶启用分页重索引

五查询行的原候选生产及消费者图已在 910C 对照。131072 个压缩位置由 4.13 增至 7.45 ms，额外峰值约 249→58 MiB。262144 个位置由 8.90 降至 7.04 ms，额外峰值约 497→58 MiB。变更页表、位置和上下文后的两次图重放逐值一致，包括空 DP 对照。整机候选仅对 262144 个或以上压缩位置启用重索引，并继承单独已验证的长档分页 attention。[设备回执](xllm-v41-csa2-paged-graph-indexer-device.json) · [长档补丁](xllm-v41-csa2-paged-long-graph-indexer.patch)

### 冷 32K 预热推进到路由专家 GEMM

mHC 复用版继续冷 32K/C16 预热，累计接纳的预填词元确实增加。rank 4 在路由专家 grouped GEMM 申请 218 MiB 时退出，未形成有效成绩。新版本将 eager 风险路径的路由块从 2048 行缩到 1024 行，沿用原静态图、原数据和原 KV 上限。长档分页组合随新整机正式入口装配，仍待真实吞吐和质量。[退出及接续](xllm-v41-routed-1024-cold32k-rearm.json) · [修改](xllm-v41-routed-expert-1024.patch)

1024 行路由块通过原生 W8A8 单卡数值对照。4097 个输入行、六路路由的均匀组与集中组均逐值相等，额外峰值约 323→184 MiB，单算子增加约 0.44～0.60 ms。测试与整机使用同一 grouped GEMM 入口源码。[回执](xllm-v41-routed-1024-device.json)

### 真实 SGLang 256K 对照的备用 A3 节点

扩展检查授权池的六个地址后，备用 910C 核对到同一 SGLang CANN 9.2.0 镜像、六份冻结权重控制文件和全部 142 个分片。备机已经接收并校验原诊断运行包，复验 128K／256K 请求摘要与 256K 逐值校验启动配置。当前七张物理卡空闲，等待八张同时空闲时再由双锁取得单机完整作用域。原队列保持，备用节点暂无真实请求或正式成绩。[预置回执](sglang-qli-virtual-service-backup-preflight.json) · [可配置预置入口](virtual-service/stage_sglang_virtual_peer_candidate.sh)

### 冷 32K 16 请求预热超时与诊断回合

1024 行路由和长档分页组合短测通过，实际接纳了全部 16 条 32K 输入。预热仍于 1200 秒退出 124，SQLite 结果表与 JSONL 无完成记录，未见该轮 OOM。沿用同一整机配置追加单条冷 32K／8 输出诊断，按实际层阶段记录设备同步边界与客户端首包，仅用于定位。[回执](xllm-v41-cold32k-warmup-timeout-and-diagnostic.json) · [诊断入口](probe_xllm_single_cold32k.py)

另测以两阶段选择和只精排并列行替代稳定全排序。全部合成试例保持逐值，262144 位置可减少额外内存，三个形状的设备耗时均增加，当前服务沿用全排序。[算子对照](xllm-v41-bounded-stable-topk-tradeoff.json)

### DeepInfer 备用节点的软件和固定模型输入

原 aarch64 镜像的 8.77 GB 归档限速传至备用节点，回读 SHA 匹配。镜像归档没有标签，载入后实际 ID 与原版一致。对同机 AISBench 客户端、已验证输入、142 份模型分片和 packed prefill 的真实入口完成预检。备机尚待整机租约，未启动服务。[备机回执](deepinfer-packed-peer-backup-assets.json) · [运行时预置工具](deepinfer-packed-service/stage_deepinfer_packed_peer_runtime.sh)

32K 单条诊断已通过完整 SSE 输出 8 个 token，首个内容 147.27 秒，总耗时 152.72 秒。4 个 8192 行的 rank 4 forward 约为 50.82／29.79／27.46／39.02 秒。采样第 20 层的注意力区间由约 956 增至 1809 ms，专家区间始终约 20 ms。该值包含诊断设备同步，正式 C16 仍以独立计分为准。主机原版 DeepInfer 质量队列因等待整机超时，备机已接续 stock 对照。[测量回执](xllm-v41-cold32k-single-diagnostic-measured.json) · [时程解析](summarize_xllm_cold_trace.py)

### xLLM 冷 Prefill 的窗口和选键对照

滑窗组在 eager Prefill 只计算每个查询块可见的键，保留参考掩码和归一化。固定 CANN 9.3.0 镜像的 910C 单卡夹具中，8192 查询行、24576 历史 token 时，设备中位从 74.18 降到 23.41 ms，额外显存峰值约从 339 降到 168 MiB。最大 BF16 绝对差 0.00098，空行逐值一致。补丁已装配到独立整机候选，真实请求和四档性能待测。 [补丁](xllm-v41-csa2-local-swa-prefill.patch) · [设备回执](xllm-v41-csa2-local-swa-prefill-device.json) · [探针](probe_xllm_csa2_local_swa_prefill.py)

FIAS 单卡合成试验使用 16 个 Q 头、1 个 KV 头、512 维和 640 个候选索引，最大 BF16 绝对差 0.00049，空行逐值一致。512 查询行、32768 个键的同分块选键对照为 34.24→33.25 ms，额外分配约 136→90 MiB。稠密夹具分块不同，暂以同分块结果判断。FIAS 未接入服务。 [设备回执](xllm-v41-csa2-selected-fia-device.json) · [探针](probe_xllm_csa2_selected_fia.py)

同版 32K 诊断已装配压缩、索引和注意力分段事件，分段计时由设备同步边界采集。当前队列还在等整机，尚无新分段时程。 [分段补丁](xllm-v41-csa2-cold-stage-split.patch)

同镜像单卡按实际窗口、因果边界、重复索引和生效分块对照。8192 行、32768 压缩键时，DeepInfer 在线稀疏的设备中位为 243.56 ms，现有有界稠密为 779.55 ms，额外峰值约从 420 降到 196 MiB。16384 键时分别为 246.16 与 181.76 ms。32768 键档的 BF16 最大绝对差 0.000244。FIAS 在相同的 32 行分块下比选键 Torch 快约 7%，仍慢于在线稀疏。

组合候选在新开关打开且 8192 行、32768 压缩键起的 eager BF16 Prefill 复用 DeepInfer 内核。上下文边界、宽度、头数、窗口和索引宽度均由入口检查。应用滑窗补丁后应用本补丁，并从此前的迁移补丁只提取 `csa2_prefill_triton.py`。真实四档按现有分段诊断的终态接续，性能和生成质量尚待验证。 [设备回执](xllm-v41-csa2-prefill-backends-device.json) · [探针](probe_xllm_csa2_prefill_backends.py) · [接入补丁](xllm-v41-csa2-prefill-donor.patch) · [迁移内核原补丁](xllm-csa2-triton-donor-integration.patch) · [整机接续脚本](queue_xllm_after_diagnostic.sh)

### DeepInfer 冷 32K DP 请求分发

原入口轮询分发。32K/C16 的最快合格控制为 normalize-once-head32 的 116.7942 token/s。其正式窗口 8 次四组同步采样中，2 次出现满组积压和另一组留空。原注意力的分段诊断也有 2/8 次。样本来自原始 StatsLogger，无法换算该现象占用的墙钟比例。

候选按在途请求数选择 DP，同数时按轮询优先。CPU 夹具验证初始 16 条均分、两条完成并取消一条后的 3 次改派、请求参数和回传。同一 head32、原冻结 32K／1024／C16 条件已经入队，依赖现有 packed 对照终态。吞吐、TTFT、TPOT、生成质量及其余三档待测。 [采样和夹具回执](deepinfer-inflight-routing/deepinfer-pr285-inflight-routing-occupancy.json) · [路由补丁](deepinfer-inflight-routing/task18_deepinfer_pr285.py.patch) · [启动补丁](deepinfer-inflight-routing/run_deepinfer_pr285_single.patch) · [接续脚本](deepinfer-inflight-routing/queue_deepinfer_inflight_routing.sh) · [CPU 探针](deepinfer-inflight-routing/probe_deepinfer_inflight_routing.py) · [日志复算](summarize_deepinfer_dp_occupancy.py)

### SGLang 256K 在下一轮 Prefill 前发布 Decode 结果

旧 256K 目标请求的 152 个长等待窗口并集为 127.74 秒，进入结果处理后主机中位为 0.365 ms。候选在同一主机的已规划 Prefill 或 Idle 槽位与上一轮 Decode 请求互斥时，先执行现有 Decode 结果处理。额外限制为普通混部、单 Pipeline stage、同步 DP 前馈和普通 KV 分配路径。共享请求、混合轮次和未启用开关时沿用原顺序。提前处理会先等待上一轮 D2H，可能改变设备和主机的重叠程度，须通过正式吞吐和耗时交叉验证。

13 个 CPU 夹具覆盖结果顺序、无重复回传和原有分支。固定镜像已核对 ForwardMode 接口。以 111.4364 token/s 的仅 Engram 256K 作为控制，归一化实际 Docker 参数后仅增加调度补丁和开关。隔离候选沿用冻结 256K／1024／C16、16 次预热和 32 次正式请求，真实成绩与质量仍待验证。正式队列同时检查路径实际触发。 [预检回执](sglang-decode-before-prefill/sglang-256k-decode-before-prefill-preflight.json) · [调度补丁](sglang-decode-before-prefill/scheduler.patch) · [启动补丁](sglang-decode-before-prefill/run_sglang_two_donor_smoke.patch) · [CPU 夹具](sglang-decode-before-prefill/probe_sglang_decode_before_prefill.py) · [启动差异核对](sglang-decode-before-prefill/verify_sglang_decode_before_prefill_launch.py) · [接续脚本](sglang-decode-before-prefill/queue_sglang_decode_before_prefill.sh)

### xLLM 四档计分备机准备

备机已有 CANN 9.3.0 基础镜像、相同原生引擎和 1017 W8A8 权重。将正式组合候选的运行包清单与备机逐项核对，1787 项复用 1774 项，传输 13 项差异文件和冻结计分资产。重建后全部条目与原包校验一致。八份冻结输入、六份模型控制文件和 142 个分片均核对，原生引擎在固定镜像中通过 CPU 帮助入口，AISBench 客户端为原 ARM64 镜像。最后快照七张物理卡空闲，备机尚未启动整机计分。 [预检回执](xllm-formal-standby/xllm-a3-formal-standby-preflight.json) · [按内容复用运行包](xllm-formal-standby/stage_xllm_standby_package.py) · [备机校验](xllm-formal-standby/verify_xllm_standby_assets.sh) · [同口径四档入口](xllm-formal-standby/run_xllm_formal_standby.sh)

### xLLM 真实冷 32K 的注意力分项

原分段诊断已完成。单条冻结 32768 输入、8 输出的首个内容为 146.51 秒，整个响应为 151.91 秒。四个 TP rank 的采样第 20 层中位索引耗时随容量为 760.16／844.65／893.29／947.91 ms，稠密打分为 126.75／185.09／239.04／798.21 ms，KV 准备为 0.90～1.55 ms。第 39 层复用索引，最后一块稠密打分中位为 789.99 ms。计时含诊断设备同步，仅用于定位。组合正式候选已接续到整机等待阶段，冻结四档成绩待验证。 [真实分段回执](xllm-v41-csa2-cold-stage-split-measured.json) · [解析入口](summarize_xllm_csa2_stage_split.py)

### xLLM C1 Prefill 索引器的因果窗口评分

第 20 层的实机索引耗时为冷 32K 的主要分项。候选融合 BF16 QK 与 FP32 头归约，每个查询块只计算因果上可能可见的压缩键，补齐屏蔽列后复用原排序与候选块选择。初次矩阵拼接版的索引不一致，保留失败数据。逐查询归约、扩大分数分块后，四个 8192 行对照的词元索引和候选块集合一致。候选块原始顺序有少量变化，消费者使用集合掩码或先按原块号排序。

按容量选择通过验证的分块后，8192／16384／24576／32768 个压缩键的设备中位约为 463.48→444.83、533.17→512.76、591.99→572.58、643.18→611.94 ms。首档额外分配约 206→137 MiB，末档约 261→240 MiB。更大的分块在后两档提高额外显存，组合阶段沿用 128 行。候选只启用同形状的 C1 生产层，原正式四档入口不变。本补丁应用于既有稀疏 Prefill 候选，运行时模块文件名为 `csa2_indexer_triton.py`。实机单卡为合成输入，整机收益待测。 [对照回执](xllm-csa2-fused-indexer/xllm-v41-csa2-fused-indexer-device.json) · [实现](xllm-csa2-fused-indexer/xllm_csa2_fused_indexer.py) · [接入补丁](xllm-csa2-fused-indexer/csa2-score-integration.patch) · [探针](xllm-csa2-fused-indexer/probe_xllm_csa2_fused_indexer.py) · [Ascend Cube 指南](https://github.com/Ascend/triton-ascend/blob/main/docs/en/programming_guide/cube_operator.md)

### xLLM 32K 预热的输出投影工作区

原组合通过 16 rank ACLGraph 重放和四提案短测。32K C16 预热在第 0 rank 的 `o_a` 分组投影申请 258 MiB 时退出。从源码回读实际失败点后，候选在长 eager BF16 路径按 1024 token 行完成同一个分组 einsum。8192 行单卡夹具逐值一致，额外峰值约 160→52 MiB。16512 行的额外峰值约 323→84 MiB，最大 BF16 差为 0.00049，设备时间 1.40→1.94 ms。短尾测试首次逐值校验失败，保留数值差异及容差结果。替换版在主机已接续原四档，备机同步同一模型文件和启动开关。正式吞吐、TTFT、TPOT 与质量待验证。 [失败和修复回执](xllm-v41-tiled-o-a/xllm-v41-tiled-o-a-warmup-recovery.json) · [补丁](xllm-v41-tiled-o-a/deepseek-v41-tiled-o-a.patch) · [单卡入口](xllm-v41-tiled-o-a/probe_xllm_grouped_output_projection.py)

### xLLM 32K 预热的 Engram 门控恢复

输出投影分块版完成 16-rank ACLGraph 短测。冷 32K/C16 预热持续 767.41 秒，rank 8 和 10 在原 Engram 门控申请 22 MiB 时退出。后继沿用原 KV 预算及四档，把门控从 256 行改为 64 行，客户端各阶段上限为 5400 秒。8192 行单卡逐值一致，额外分配少 78.75 MiB，设备耗时 12.88→49.90 ms。主机已接续，备机同步。 [失败与恢复回执](xllm-engram-gate-recovery/xllm-v41-engram-gate-warmup-recovery.json) · [单卡入口](xllm-engram-gate-recovery/probe_xllm_engram_gate_rows.py) · [超时条件接续](xllm-engram-gate-recovery/queue_xllm_after_warmup_timeout.sh)

独立候选参考 DeepInfer 和 vLLM-Ascend 的融合门控，QuaRot 沿用 xLLM 原 32 维分块。8192 行混合旋转夹具中，128 行融合门控为 8.13 ms，64 行原门控为 51.69 ms。额外峰值约 340 与 346 MiB，BF16 最大差 0.001953125，符合该夹具的绝对和相对容差，屏蔽行逐值一致。可选服务入口已装配，真实请求的质量和性能待核对。运行时模块名为 `engram_fused_gate.py`。 [融合实现](xllm-engram-gate-recovery/xllm_engram_fused_gate.py) · [模型接入](xllm-engram-gate-recovery/engram-fused-integration.patch)

在固定模型 QDQ 的 CPU 夹具中，前两种尺度分散的 Q/K 向量都能用单尺度 INT8 精确往返。扩大尺度差后，仅 1/64 个完整的 128 行键页能精确打包。通过打包的抽样点积逐值一致。真实模型分布和原生索引器待验证。 [INT8 夹具回执](xllm-csa2-fused-indexer/xllm-v41-indexer-lossless-int8-cpu.json) · [算术探针](xllm-csa2-fused-indexer/probe_xllm_indexer_lossless_int8.py)

### xLLM 32K 预热的 Engram 投影与 KV FP8 工作区

64 行 Engram 版通过整机短测，32K/C16 预热运行 766.49 秒后退出。rank 8 在 Engram 全部输出分配处申请 642 MiB，rank 10 在 KV 的 FP8 舍入处申请 34 MiB，AISBench 暂存库的完成记录为 0。

后继先保留 Engram 所需输出，再按 512 行执行投影和原 64 行门控，减少整批中间投影的驻留。KV 舍入在 eager 路径按 1024 行写回本轮独立的 KV 张量。真实形状的 910C 单卡夹具中，8192 行 Engram 额外峰值约 746→371 MiB，BF16 最大差 0.001953125，在夹具容差内。16512 行 KV 舍入逐值一致，额外峰值约 429→27 MiB。修复版沿用原模型、KV 预算和计分口径，主机已接续，备机完成同一模型包预检，真实四档待验。 [失败及设备回执](xllm-prefill-allocation-recovery/xllm-v41-prefill-allocation-warmup-recovery.json) · [Engram 补丁](xllm-prefill-allocation-recovery/deepseek_v41_engram.patch) · [KV 补丁](xllm-prefill-allocation-recovery/deepseek_v41.patch) · [设备探针](xllm-prefill-allocation-recovery/probe_xllm_prefill_allocation_recovery.py)

### Ascend A3 原生 QLI 的索引集合与精排开销

在固定的 SGLang CANN 9.2.0 单卡组件容器中，对照同一 INT8 构造输入解量化后的 xLLM 评分与原生 QLI。8192 行、32768 键的生成模式计算为 14.23 ms，PyTorch 参考为 283.44 ms。1651 行词元索引集合和 2615 行候选块集合不同。按参考分数检查，分别有 1649 行和 2614 行低于参考截断分数，词元最大差为 0.00178。原生端保持了当前夹具的因果边界和目标数量。

把词元候选扩大至 1024 后覆盖该夹具的参考 Top512。已核对原生候选块上限为 2048，扩大到 2560 被内核拒绝。词元候选按 FP32 重新评分和稳定排序后全部匹配，但独立对照中 PyTorch 取键再评分为 254.01 ms，拆开昇腾点积和头归约后为 229.45 ms，参考词元选取为 142.93 ms。保留单内核发生向量缓冲区对齐失败的记录。模型服务仍沿用原选择。 [设备回执](xllm-native-qli-cutoff/xllm-v41-native-qli-cutoff-and-rerank.json) · [对照探针](xllm-native-qli-cutoff/probe_qli_mode1_exact_inputs.py) · [候选精排](xllm-native-qli-cutoff/xllm_indexer_shortlist_rescore.py)

### 单机 xLLM 的 DP Prefill 预算

双分配修复版的冷 32K/C16 预热运行了 799.35 秒，随后 rank 8 在 attention 的 `hc_post` 申请 642 MiB 时退出，原 SQLite 完成记录为 0。原启动为 DP4、EP16、全局 16 序列和 32768 token，每次 Prefill 切片 8192 token。现有按 DP 组记账的预算在独立 Prefill 角色生效。

独立候选通过可选环境开关在混部启用同一预算规则。当前配置计算出每组每轮最多 8192 个 Prefill token，保留原全局上限。续片和新到 Prefill 走同一记账入口。实际 ARM64 容器已完成调度对象重编译、隔离引擎链接和 CPU 帮助入口验证。主机与备机已验证新引擎摘要，主机接续原四档。实际运行时预算日志、内存和正式吞吐待后续回执。 [失败与构建记录](xllm-colocated-dp-budget/xllm-v41-colocated-dp-budget-recovery.json) · [调度补丁](xllm-colocated-dp-budget/continuous-scheduler.patch) · [隔离构建](xllm-colocated-dp-budget/build_xllm_colocated_dp_offline.sh) · [编译链接入口](xllm-colocated-dp-budget/build_xllm_scheduler_overlay.py)

首次取得整机后，16 个 rank 的启动参数已生成，进程因 ELF 搜索路径保留了 `$ORIGIN` 前的反斜杠，在模型加载前找不到包内的 `libetcd_wrapper.so`，退出码为 76。重链入口修正 Ninja 命令传给链接器的 RPATH，并检查成品 ELF。主机和备机均在固定 ARM64 镜像的实际包布局中通过动态库解析和 CPU 帮助入口。主机已接续原冷态四档，备机运行包的 1787 个条目仅替换引擎。 [修复回执](xllm-colocated-dp-budget/xllm-v41-relocated-runtime-recovery.json) · [目标运行包预检](xllm-colocated-dp-budget/verify_xllm_relocated_runtime.sh)

12 月 7 日 00:09，重链接引擎成功启动整机服务。实际短请求生成 16 token，16 个 rank 均有 ACLGraph 重放，8 轮共提出 32 个草稿 token，接受 10 个。主调度器记录每组 Prefill 预算为 8192 token。AISBench 开始冷态 32K/C16 预热，正式计分待收取。同机 vLLM 参考测试继续等待 xLLM 四档合格。 [真机短生成与预算回执](xllm-colocated-dp-budget/xllm-v41-colocated-dp-budget-live-smoke.json)

冷 32K 预热已接纳全部 16 条请求，采样时前缀命中为 0。rank 4–7 首先因 DSpark 扩展缺少 `selected_embeddings` 退出，末次设备归属检查期间已有 rank 退出，SQLite 完成记录为 0。追查固定调度源码发现，DP 组预算为零时，原实现会把没有 Prefill 行的请求加入运行集合。ARM64 对照复现新请求和续片两种情况。修复后被延迟的请求留在原队列，另一 DP 组继续执行，两项无组预算限制的夹具也通过。该缺陷是否触发本次 DSpark 错误仍需同口径实机复验。 [预热失败回执](xllm-colocated-dp-budget/xllm-v41-colocated-dp-prefill-warmup-failure.json) · [原生对照回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-dp-prefill-deferral-probe.json) · [队列补丁](xllm-colocated-dp-budget/dp-prefill-deferral/scheduler_policy.patch)

复现对照时，将已应用补丁的 `scheduler_policy.cpp` 和夹具放入独立阶段目录，并把 `xllm-colocated-dp-budget` 加入 `PYTHONPATH`。原生对照入口复用固定版本的 ARM64 Ninja 构建和原调度库，整机候选只重链这一修复与已验证的混部预算对象。 [原生夹具](xllm-colocated-dp-budget/dp-prefill-deferral/probe_prefill_dp_deferral.cpp) · [对照入口](xllm-colocated-dp-budget/dp-prefill-deferral/run_prefill_dp_deferral_probe.py) · [引擎重链入口](xllm-colocated-dp-budget/dp-prefill-deferral/link_verified_scheduler_candidate.py)

### DSpark 在其他 DP 组仍执行 Prefill 时的输出

普通本地 Decode 遇到其他活跃 DP 的 Prefill 时，DSpark 会复用 Prefill 扩展路径处理一次目标前向。旧输出只填已选行，扩展端还会读取独立的 `selected_embeddings`。候选仅在目标 DSpark 的该回退条件下同时保留完整辅助隐藏状态和按 logits 顺序选出的样本行。固定 ARM64 原生对照验证了非连续采样索引、缓存续接、空 DP 填充和普通投机验证。该候选独立于已排队的调度修复，真机使用范围和收益需进一步验证。 [CPU 对照回执](xllm-colocated-dp-budget/dspark-dp-fallback/xllm-v41-dspark-dp-fallback-cpu.json) · [源码补丁](xllm-colocated-dp-budget/dspark-dp-fallback/dspark-fallback-context.patch) · [复现入口](xllm-colocated-dp-budget/dspark-dp-fallback/run_dpspark_context_probe.py)

原生对照使用固定 ARM64 Ninja 构建。将补丁中的三个文件、夹具和入口放在独立阶段目录，把父目录 `xllm-colocated-dp-budget` 加入 `PYTHONPATH`，并将修改后的头文件挂载到源码树的原位置。合并引擎复用已通过对照的调度库，两个新增对象进入原有的投机执行库和运行时库。备机运行包的 1787 项仅替换引擎，库解析和帮助入口复验退出 0。 [原生夹具](xllm-colocated-dp-budget/dspark-dp-fallback/probe_dpspark_context.cpp) · [合并引擎入口](xllm-colocated-dp-budget/dspark-dp-fallback/link_dpspark_fallback_candidate.py)

### SGLang 短输入档的客户端时间上限

使用双供体候选前三档和仅启用 Engram 的 256K 逐请求时钟，按 C16 的总占用时间和最长请求复算。32K 的正式吞吐暂定下限为 553.61 token/s，整批必须在 59.19 秒内完成。若保留本轮首 token 后的客户端耗时，即使把首 token 等待降到零，整批仍至少需要 63.90 秒，吞吐至多 512.81 token/s。若保持本轮平均首 token 等待 7.98 秒，平均首 token 后耗时需要从 31.95 秒降至最多 21.62 秒。128K 也有单条首 token 后耗时超过整批预算。这里使用的是客户端时间，尚需实机区分调度间隔、前向执行和结果发布。 [四档复算](sglang-short-phase-trace/phase-capacity.json) · [复算入口](sglang-short-phase-trace/sglang_client_phase_capacity.py)

短档诊断已用同一镜像、原双供体开关和冻结输入完成 32K、64K 两档启动预检，预检未启动服务或取得设备。只排入 32K/C16 跟踪，等待现有 SGLang 发布实验结束，保留另一档供验证需要时使用。跟踪沿用四个 TP rank 的结果回收、下一批模式和全局 Extend 观测，报告首 token 后的耗时构成。 [预检回执](sglang-short-phase-trace/sglang-short-phase-trace-preflight.json) · [执行入口](sglang-short-phase-trace/run_sglang_mixed_trace.sh) · [队列入口](sglang-short-phase-trace/queue_sglang_short_phase_trace.sh)

首次排队后发现所选采集器缺少下一批模式和拷贝就绪字段。旧等待进程在服务启动前退出，重新用已经验证过的采集器从固定调度源码生成挂载文件，并复核两档冻结输入摘要一致。新队列同时检查两个采集文件的摘要和实际产出的字段。复现时用采集器的两个位置参数传入固定调度源码和生成的 `scheduler.py`，并将通用跟踪工具与生成文件放在同一工具目录。 [采集器源码](sglang-short-phase-trace/sglang_scheduler_trace.py)

### DeepInfer 按可接纳 Prefill 的 DP 组安排批次

32K head32 候选已测 116.79 token/s。在保留其首 token 后的平均耗时时，即使首 token 等待归零，C16 的吞吐上限仍为 156.36 token/s，低于同机 vLLM 的 369.07。另一轮带模式探针的旧调度对照中，每 rank 的前向总计数与已标注模式计数有缺口，原探针排除了占位批次。按模式匹配前保留这部分未归因时间。 [时长复算与取舍](deepinfer-prefill-coalescing/deepinfer-32k-prefill-coalescing-motivation.json)

候选复用现有全组统一步型的投票和二次非空检查。仅在启用新调度时，两个可接纳的 DP 组可立即一起 Prefill。只剩一个组时有有限次数的等待，已开始的续片和终止请求可立即通过。ARM64 原生扩展和四进程 Gloo 调度验证通过。用原服务目录及固定镜像核对了关闭和启用两种配置，原 ANY 投票间隔仍为 1。独立启动包已预置，未启动 NPU 服务，实际等待、质量及端到端收益待复验。 [原生与加载回执](deepinfer-prefill-coalescing/deepinfer-prefill-coalescing-native.json) · [调度补丁](deepinfer-prefill-coalescing/prefill-coalescing.patch) · [启动入口补丁](deepinfer-prefill-coalescing/launcher-prefill-coalescing.patch)

### 1P1D 两侧匹配配方预检

单机运行包中的 23 项 SGLang 算子有 22 项符合双机归档。剩余的 `libsglang_v41_a3_opapi.so` 已从历史运行目录找回，并按原 SHA 校验后装入独立双机运行包。两侧分别复核了全部 23 项、固定 Mooncake 依赖和补丁、六份模型控制文件以及索引中的 142 份权重分片。Prefill 节点另从已核对的客户端输入复用八份冻结数据。

两侧已生成 SGLang 轮询 Prefill 和 vLLM DP4×TP4 匹配启动参数，核对节点接口以及每节点两套各 16 份的原有设备锁文件。SGLang 的 `--chunked-prefill-size` 声明沿用归档，启动后还需读取实际生效的 chunk 大小。两侧均未取得设备锁，未起角色服务或执行 KV 交接，保留单机优先顺序。 [双机准备回执](pd-sglang-reference-preflight/pd-sglang-matched-role-preflight.json) · [角色准备](pd-sglang-reference-preflight/stage_sglang_pd_reference_role.sh) · [匹配角色核对](pd-sglang-reference-preflight/check_matched_pd_pair_role.py)

### xLLM 主备的同机 vLLM 单机对照

主机待执行的 vLLM 对照缺少压测入口要求的 `datasets/manifest.json`。按 Foundry 归档核对 8 份现有输入、6 份模型控制文件及配置指纹后补入原清单。备机同样通过数据核对，vLLM 启动参数经路径替换后与归档一致，四档各有独立预热和正式命令。两处预检均未启动压测，主队列保持原先的整机等待和同机复测顺序。 [主备预检回执](xllm-vllm-same-host-standby/vllm-same-host-standby-preflight.json) · [输入与命令核对](xllm-vllm-same-host-standby/verify_vllm_reference_runtime.py) · [备机准备](xllm-vllm-same-host-standby/stage_vllm_same_host_standby.sh)

### 四个框架的同机备选运行包

在已准备 xLLM 和 vLLM 的 910C 备机补齐 SGLang 原版、SGLang 双供体和 DeepInfer。两套 SGLang 的启动参数直接绑定各自已计分的命令，重绑定本机路径后，每套核验 305 项资产、8 份输入和 8 条干运行命令。DeepInfer 复用固定 A3 原生包，核对了算子文件、8 份输入和配置，并在 CPU 容器通过原生扩展与 FlashMLA 接口导入。四套框架使用同一权重目录及两套现有设备锁，本轮没有启动服务。 [同机备选回执](matched-four-framework-standby-preflight/matched-four-framework-standby-preflight.json) · [SGLang 启动入口](matched-four-framework-standby-preflight/run_sglang_same_host_standby.sh) · [DeepInfer 启动入口](matched-four-framework-standby-preflight/run_deepinfer_same_host_standby.sh)

预置时将两份共享输入校验脚本与相应框架的准备入口放在同一运行目录。SGLang 移植已计分的静态资产和启动命令，DeepInfer 在原 ARM64 包基础上复用备机已核对的数据。 [共享数据准备](xllm-vllm-same-host-standby/prepare_vllm_standby_reference.py) · [共享输入核对](xllm-vllm-same-host-standby/verify_vllm_reference_runtime.py) · [SGLang 资产清单](matched-four-framework-standby-preflight/collect_sglang_standby_assets.py) · [DeepInfer 资产核对](matched-four-framework-standby-preflight/verify_deepinfer_standby.py)

原 DeepInfer packed Prefill 作业在等待整机租约时退出 73，保留终态。相同候选已在另一个现成运行时中校验并接续，依次等待该宿主上的 stock Chat 检查和 SGLang 256K 诊断，然后执行候选质量检查与冷 32K/C16。备用队列确认存活，原节点的在途路由对照保持原调度。 [接续回执](matched-four-framework-standby-preflight/deepinfer-packed-backup-rearm.json) · [接续入口](matched-four-framework-standby-preflight/queue_deepinfer_packed_backup.sh)

### xLLM 四提案候选启动退出

复核 Quay 的 A3 ARM64 开发标签和镜像配置，固定底座仍为 CANN 9.3.0。DP Prefill 延迟候选在 910C 主机上启动后，实际二进制与收包摘要一致，16 个 rank 都在选项校验拒绝 `--num_speculative_tokens=4`。当前引擎的 V4.1 grouped-KV 路径要求零提案，服务未进入预热，无法据此判断 Prefill 调度修复或四档性能。 [镜像与启动回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-four-proposal-startup-rejection.json)

### 从实机验证过的 ACL 构建树恢复四提案候选

之前跑过四提案短生成的引擎从 ACL 候选树读取缓存。后续重链漏掉该目录的只读挂载，链接到上游基础树的 `libcommon.a`，将零提案限制带回发布包，另一个混部回退候选也受影响。修复后读取原 ACL 构建树，只替换已验证的 Prefill 策略对象，保留 DP 预算对象与四提案支持库。ARM64 重链、ELF 检查及帮助入口均通过。实际 16 rank 启动及四档成绩仍须实机确认。 [重链回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-acl-correct-base-relink.json) · [隔离启动脚本](xllm-colocated-dp-budget/dp-prefill-deferral/run-acl-relink.sh) · [重链代码](xllm-colocated-dp-budget/dp-prefill-deferral/relink_acl_scheduler_candidate.py)

### DSpark 混部回退候选恢复 ACL 构建基线

旧回退包同样链接到了上游基础树。新候选使用已通过实际短生成的 ACL 构建树重编 DSpark 的隐藏态处理及 Worker 文件，继承主队列的 Prefill 调度归档。ARM64 CPU 夹具确认跨组 Prefill 时的两份隐藏态及 cache 顺序，覆盖空组、普通验算和草稿输出。链接后核验实际 ELF、回退符号和四提案标记。设备路径和端到端收益待测。主队列若再次出现缺少 `selected_embeddings`，可按相同口径复测此候选。 [重链入口](xllm-colocated-dp-budget/dspark-dp-fallback/run-dspark-fallback-on-acl.sh) · [结果回执](xllm-colocated-dp-budget/dspark-dp-fallback/xllm-v41-dspark-fallback-on-acl.json)

### xLLM 主机补齐四框架同机对照

主机复用四个固定 ARM64 镜像和 vLLM 的冻结输入。SGLang 原版、双供体两臂各核对 305 项资产、8 份数据和 8 条干运行命令。DeepInfer 核对原生扩展和 FlashMLA 的 CPU 加载。两者与现有 vLLM 跟随使用同一模型及两套设备锁。SGLang 首次预检拒绝了有效的同名模型路径，改为核对容器挂载目标及实际路径后通过。原版对照跟随现有 xLLM、vLLM 队列，本轮只完成预检与入队。 [主机回执](matched-four-framework-standby-preflight/matched-four-framework-primary-preflight.json) · [参考队列入口](matched-four-framework-standby-preflight/queue_matched_primary_follow.sh)

### SGLang 仅在 Decode 拷贝完成时提前发布

已有目标请求跟踪中，目标外提交后的 Decode 等待并集约 127.74 秒，结果处理本身的主机中位为 0.365 毫秒，等待期间的真实拷贝就绪状态仍待采集。新模式复用现有不相交批次检查，只在已记录的 NPU 拷贝事件明确返回就绪时提前发布。已在固定 ARM64 镜像通过 25 个调度夹具，并与已计分的仅 Engram 启动参数核对。原对照保留独立队列，候选运行时效果待测。将增量补丁应用于同目录的旧提前发布候选。 [增量补丁](sglang-decode-before-prefill/ready-copy-publication.patch) · [预检回执](sglang-decode-before-prefill/sglang-256k-ready-copy-publication-preflight.json)

### 旧 xLLM 三档最长出帧停顿复算

从合格的 32K、64K 和 128K SQLite 逐请求时间戳复算最长全局无帧间隔，分别为 44.37、76.68 和 105.94 秒。保持其他区间不变时，删除这一个间隔后 32K 和 64K 仍分别比 vLLM 参考多用 150.48 和 120.56 秒。128K 追平参考需压缩 46.84 秒，短于观察到的停顿。该计算用于判断哪一档优先检查同步调度，当前 CANN 9.3 实测仍待整机。 [复算脚本](analyze_xllm_longest_stream_gap.py) · [原件摘要与结果](xllm-pr2844-longest-stream-gap.json)

### 重链后的 xLLM 候选完成 16-rank 真机短生成

完整单机租约下启动 CANN 9.3 正式候选 `9a2913e8…`。11-token 请求真实生成 16 token，所有 16 个 rank 都回放目标 ACLGraph。8 轮验证实际提出 32 个草稿 token，接受 9 个。每个 DP 组的预填预算为 8192 token。冷 32K 预热实测进入并发 16，采样点前缀命中为 0。此回执覆盖短生成与预热起步。 [真机短生成回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-acl-correct-base-live-smoke.json)

### xLLM 新引擎第一轮冷 32K 预热

16 条请求各返回 1024 token，输入 SHA 校验和冷前缀检查通过。首次预热的客户端墙时为 1480.45 秒，期间有 12 个编译文件发生变化，验收流程保留原件后以同一数据重跑。该轮服务器平均 TTFT 494.22 秒，首 token 后均值 914.18 秒。全部请求已获得首 token 的两次采样间隔约 101.53 秒，进程计时中的目标路径增量 57.63 秒，草稿路径 14.10 秒，验证 0.20 秒。计时包含主机准备和等待，可用于选择后续观测点。 [预热稳态检查与现场计时](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-32k-first-warmup-diagnostic.json)

### xLLM 冷 32K 首轮预热的目标图捕获

对 16 个 rank 的目标 ACLGraph 日志按同一主机时钟配对 48 段捕获窗口，合并重叠后为 15.62 秒，约占 1480.45 秒客户端墙时的 1.05%。所有 rank 的首个实测目标回放都使用 20 行图，12 个 rank 当轮有 20 行，4 个 rank 有 5 行。该采样支持优先分析重复执行的目标前向和同步等待。请求行布局下的实际 KV 容量由图元数据维护，回放单行日志的容量字段依赖另一处元数据。 [图捕获分析脚本](analyze_xllm_acl_capture_window.py) · [原件摘要和结果](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-32k-acl-capture-audit.json)

### xLLM 冷 32K 通过稳态预热并进入正式批次

第二轮预热的全部 16 条冻结输入均返回 1024 token，前缀命中为 0，编译活动检查通过。客户端墙时为 1405.29 秒，较同一服务的首轮短 75.16 秒。服务端平均 TTFT 为 481.05 秒，平均 TPOT 为 855.79 毫秒每 token。原作业已进入 32 条的正式 32K/C16 阶段。两条同机参考等待队列已安全续接，使用原来配方和等待条件。 [实机预热及正式入口回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-32k-steady-warmup-and-formal-entry.json)

### DeepInfer 32K 在途路由同机对照

固定 head32 Prefill、内存上限、运行镜像和输入的同机正式结果中，原调度为 116.79 TPS，在途路由为 98.17 TPS，下降 15.95%。在途路由的平均 TPOT 从 102.4 升到 125.4 ms/token，平均 TTFT 从 31.23 升到 34.40 秒。两臂各 8 个 DP 同步步进采样中，满组排队且别组有空位的情况由 2 次降为 0 次。这组样本支持机制指标改善，端到端结果支持保留原调度作为性能对照。 [32K 正式回执与采样](deepinfer-inflight-routing/deepinfer-pr285-inflight-routing-32k-qualified.json)

DeepInfer 的四个驱动 rank 在原对照与候选窗口内，主机 Decode 步平均从 325.22 升到 382.19 ms，混合运行模式的设备前向从 293.48 升到 339.17 ms。计时区间可能重叠，供下一步检查前向与同步。 [DeepInfer 计时与原件指纹](deepinfer-inflight-routing/deepinfer-pr285-inflight-routing-32k-qualified.json)

### SGLang 256K 提前发布的同机结果

16 个 rank 的服务日志都记录了提前发布。正式 32 条各 1024 token，经独立 SQLite 核对通过，实际启动参数与仅 Engram 控制只差调度代码和开关。吞吐从 111.44 降到 97.15 TPS，平均 TPOT 从 87.0 升到 103.1 ms/token。保留仅 Engram 作为 256K 对照，并用短档跟踪区分上一轮拷贝何时完成。 [正式回执](sglang-decode-before-prefill/sglang-256k-decode-before-prefill-qualified.json)

### SGLang 32K 实测拷贝就绪与 Prefill 关联等待

固定 C16 诊断的 32 条各完整生成 1024 token。目标请求四个 TP rank 各记录 310 次观察，后继批次提交前的拷贝事件全部为 pending。50 次全局 Extend 后继批次中，每个 rank 的结果等待约 34.43 秒，包含的后继批次主机提交约 34.02 秒，占 98.8%。这 50 个窗口在每个 rank 内无重叠。现有仅就绪提前发布模式在观测窗口没有触发机会，后续优先定位 Prefill 提交中的主机等待与设备工作。 [32K 跟踪及原件指纹](sglang-short-phase-trace/sglang-32k-copy-readiness-measured.json)

### DeepInfer packed 由取得整机租约的节点接续

两次准备期间均出现空闲卡从 8 张降到 7 张的情况。新的独立等待入口在原主机取得两套设备锁并通过闲卡检查后，才核实备机 packed 进程仍只有一个等待子进程。验证其终态后进入原样的 quality 和 formal 路径。备机已进入实际测试时由它继续执行。部署预检通过，两端在已采样时刻仍处于等待，当前无 packed 正式分数。 [等待移交回执](matched-four-framework-standby-preflight/deepinfer-packed-lease-gated-handoff.json) · [租约后移交的入口差异](matched-four-framework-standby-preflight/lease-gated-backup-handoff.patch)

### xLLM 32K 四提案验证的分页键回放

用正式运行包的 CSA2 attention 源码测了 34816 容量、每请求 5 行、四个请求槽位。四条均活跃时，单卡 ACLGraph 回放中位从 6.03 降到 3.78 ms；只有一条活跃时从 6.04 降到 3.58 ms。两个页表布局上的 BF16 最大绝对差不超过 0.000244141。独立候选仅在该容量、C1、四个 5 行槽位和显式开关均匹配时走分页，旧长档分支保持原门槛。真机服务的正式收益仍待测。 [探针](probe_xllm_csa2_short_verify.py) · [单卡回执](xllm-v41-csa2-short-verify-paged-device.json) · [独立候选补丁](xllm-v41-csa2-short-verify-paged.patch)

### DeepInfer packed 使用独立的只读源码树

取得真实整机租约和备机终态后，首次 packed 容器在只读源码的嵌套文件挂载阶段以 125 退出。恢复入口先复制原运行源码树为 `packed-source`，将 `attention_backend.py` 放入 `deepinfer/model_executor/layers/`，并将 `attention_prefill_packed.py` 放入 `deepinfer/ascend_910c/ops/`。核对两处文件后将源码树整体只读挂载。固定 A3 镜像中已成功导入打包模块和原生扩展，重新接入整机等待。原服务与正式入口保留相同的参数。 [恢复回执](deepinfer-packed-service/packed-source-overlay-recovery.json) · [启动差异](deepinfer-packed-service/packed-source-overlay-recovery.patch)

### xLLM CANN 9.3 冷 32K 正式成绩

单机 C16 的 32 条各完成 1024 token，冷前缀、冻结数据、编译稳态与设备归属均通过。正式 8.9799 TPS，平均 TTFT 326.20 秒，平均 TPOT 1425.3 ms/token。独立 SQLite 重算确认客户端墙时 3649.04 秒，其中 2570.71 秒同时存在等待首 token 和流式输出。最长全局停顿 164.38 秒，反事实删除后约 9.40 TPS。原作业进入 64K 预热。同机备机的独立分页候选完成清单和加载检查，1787 项资产中仅 attention 文件变化。 [正式回执与独立复算](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-formal-32k-qualified.json)

### DeepInfer packed 使用设备端掩码通过同步保护

修复挂载后的首次启动，在真实 model profile 的 packed Prefill 调用处因 `nonzero` 触发 NPU 同步保护，质量入口退出 76。新候选用设备端前缀计数整理固定页并传递有效长度，空页在合并时屏蔽。固定 ARM64 镜像的单卡测试保留同步保护，完整和混合 3 种用例均等值通过。2048 行算子中位从 80.64 降到 29.66 ms，BF16 最大绝对差 0.000488281。512 行混合用例增加额外显存峰值，后续整机确认容量和实际性能。新私有运行包复验通过并进入等待。 [验证回执](deepinfer-packed-service/packed-prefill-device-mask-validated.json) · [增量补丁](deepinfer-packed-service/packed-prefill-device-mask.patch) · [单卡探针](probe_deepinfer_packed_device_mask.py)

### DeepInfer 大型 FP32 权重分块装载

设备端掩码候选在普通权重加载阶段退出 78。142 个分片的表头中，`mtp.2.head.weight` 是唯一对应 2.47 GiB 设备临时分配的张量。改为约 64 MiB 逐块上卡，保留现有设备端类型转换。固定镜像内 CPU 跨块对照通过。在 910C 单卡的 6601×5120 FP32 转 BF16 对照中结果逐位一致，额外设备显存峰值从 128.93 MiB 降到 64 MiB。补丁应用于既有私有源码树，packed 算子指纹一致。整机质量和端到端成绩待测。 [验证回执](deepinfer-packed-service/packed-weight-load-chunked-validated.json) · [增量补丁](deepinfer-packed-service/packed-weight-load-chunked.patch) · [单卡探针](probe_deepinfer_chunked_weight.py)

### xLLM CANN 9.3 冷 64K 稳态预热和正式入口

64K/C16 的 16 条预热各返回 1024 token，冷前缀、冻结输入、编译稳态及 SQLite 时序均通过，预热输出为 7.7529 token/s。正式 32 条已启动。与同一进程的 32K 稳态预热相比，64K 平均首 token 后耗时从 875.47 升至 1198.32 秒，草稿接受比例 60.75%→61.53%。按 16 个并发槽位且首 token 后耗时不变估算，即使 TTFT 为零也约为 13.67 token/s。接续拆解目标验证前向与跨 rank 等待。 [预热与服务器独立复核](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-64k-warmup-verified.json)

### xLLM DSA 目标图的跨 DP 主机等待探针

已按当前实机安装指纹确认，DSA request-layout 在线回放先同步各 DP 的图签名，再同步图缓存存在位，命中缓存时也进入两次同步。独立诊断包加入默认关闭的主机计时。开启后按 rank 与 bucket 每 16 步采一条，每 runner 最多 32 条，记录是否重捕获以及两段耗时。CPU 调用夹具和备用运行包预检通过。正式运行保持原包，真实设备时间与端到端分解待测。 [探针回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-acl-dp-graph-communication-probe-preflight.json) · [增量补丁](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-acl-dp-graph-communication-probe.patch)

### DeepInfer 权重分块实际命中与整机并用证据

整机启动记录 10 条大型 MTP 权重分块装载、8 条完整 HF 装载日志，随后其他 rank 在参数物化阶段退出。下一轮通过主机 PID 与容器 cgroup 核对，另一个容器在全部 16 逻辑设备并发分配显存，单设备采样达 43450 MiB。DeepInfer 此轮在创建 542 MiB 的专家权重失败。新入口在已有双锁和空闲快照上核对近 90 秒新启动的 Ascend 容器，继续采集进程归属。整机质量和正式成绩待隔离复验。 [实测回执](deepinfer-packed-service/packed-weight-startup-resource-overlap.json) · [归属采样](deepinfer-packed-service/observe_deepinfer_startup.py) · [启动核对](deepinfer-packed-service/check_recent_ascend_containers.py)

### xLLM 缓存图一致时合并两次跨 DP 通信

在同一次 all-gather 中，各 rank 声明已缓存的完整图签名。所有 rank 的声明都与当前签名逐值匹配时，跳过后续 presence all-reduce。任一 rank 未命中、布局改变或声明过期时沿用原同步。四个 910C 逻辑设备的真实 HCCL 探针，各 rank 通过 9 种状态，稳定缓存中位耗时约 0.701→0.387 ms。此结果测量通信本身，目标模型复验待测。 [设备回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-acl-dp-graph-cached-presence-device.json) · [补丁](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-acl-dp-graph-cached-presence.patch) · [设备探针](probe_xllm_acl_dp_graph_cached_presence.py)

### SGLang 虚拟页表构建的融合反例

合并后的页表及候选元数据在五组 910C 单卡输入上与原路径逐值相同，覆盖重复候选、非法候选和未对齐的末页。2048 行、262144 结尾的准备耗时由 11.86 升到 460.00 ms。分段对照中，页表散写内核约 417.13 ms，候选映射约 10.19 ms。仅调整 Torch 中索引算术的时序为 11.83→11.82 ms，仍使用既有 Torch 准备。 [设备分段回执](qli-virtual-page-table-preparation/sglang-qli-fused-and-attributed-device.json)

### xLLM 后续正式档独立复算

三个正式档一旦可读，即使用已验证的 SQLite 与服务器日志复算，同时检查同阶段设备归属。在此前 32K 的全部原件上，复算得到 8.9799 token/s，并通过 116 个任务独占样本的检查。 [复算入口](audit_xllm_formal_phases.sh)

### SGLang 冷 32K 的纯 Decode 图设备采样

在已保存的 32K 请求时间线中，目标 TP 组找到了 93 轮同时满足本地 C4、图运行及全局无 Extend 的 Decode。新入口沿用原双供体镜像和 C16 冻结输入，只在目标 TP 首卡采一次 worker 轮。离线映射要求 scheduler 与 worker 成员唯一且图标记有效，再核对实际 host launch、设备 flow 和 kernel CSV。设备统计计算真实采样区间的并集。原配方干运行和采样条件夹具已通过，真机采样在同节点 DeepInfer 完成后接续。 [预检](sglang-short-decode-device/short-decode-profiler-preflight.json) · [采样器](sglang-short-decode-device/profile_member.py) · [设备摘要](sglang-short-decode-device/summarize_short_decode_device.py)

### DeepInfer 整机 packed profile 和 HTTP 就绪

同一任务容器记录 16 条完整权重加载、16 条运行时适配，随后出现 512 条 2048 行全部进入 packed Prefill 的整机启动 profile。74 个完整启动期快照未见外部设备进程，单设备观察峰值 62805 MiB。模型 HTTP 入口已就绪，真实请求质量与正式计分继续单独核对。 [启动回执](deepinfer-packed-service/packed-profile-http-ready.json)

### xLLM 长档缺失时的独立续测预置

私有续测入口复用已运行的同一引擎与启动脚本，只允许调整有上限的计分时限，并从真机原件识别已经通过和缺失的档位。备选预检识别 32K 合格、64K 正在计分、128K 和 256K 待运行。当前继续原计分过程。 [预检与入口](xllm-colocated-dp-budget/dp-prefill-deferral/long-phase-recovery/preflight.json)

### DeepInfer 32K Chat 诊断与正式启动

四条真实服务冒烟均返回约定的 16 个 token。32K/C16 Chat 检索的两个短对照和四个插入位置均逐条完全匹配，长请求 16/16。原日志上限已在启动 profile 用完，现有日志只证明 profile 中的 packed 调用。独立请求审计版在冒烟完成后开始记录真实输入，CPU 预检已过。现行冷 32K 正式按配方运行，packed 开启、审计关闭。 [装载、质量和正式启动回执](deepinfer-packed-service/packed-profile-http-ready.json) · [请求审计预检](deepinfer-packed-service/packed-prefill-after-smoke-audit-preflight.json)

### 同机参考在原 xLLM 释放设备后接续

原 vLLM 等待器要求 xLLM 的四个正式档均通过，导致缺档会阻断同机参考。新入口核对原引擎并等待实际终态与容器释放，再由既有双锁保护 vLLM 和后续参考。旧的两个任务等待器及其 sleep 子进程继承了交接锁。核对文件描述符归属后完成转交，重新获取原锁，新等待器以关闭该描述符的方式启动。夹具覆盖非零退出后的可接续与运行中容器的阻挡。同机参考结束后，续测队列读取原始资格回执，只选择缺档。 [交接回执](xllm-colocated-dp-budget/dp-prefill-deferral/long-phase-recovery/reference-queue-handoff.json)

### DeepInfer 冷 32K 计分窗的编译影响

packed 配置的 C16、32K 输入及 1024 输出正式窗口完成 32/32，设备 9 个快照均为本任务独占，诊断输出吞吐 154.8738 token/s。正式窗仍有 113 项编译相关文件改变，包含 14 个 NPU 二进制，未达到稳态资格。已从同次运行逐值复核并复制这 14 项，缓存证明包含 240 个 NPU 二进制。关闭审计的同配置补测排在当前 SGLang 短档采样之后。 [诊断与缓存准备](deepinfer-packed-service/packed-32k-compile-affected-diagnostic.json) · [独立正式资格复算](deepinfer-packed-service/audit_deepinfer_packed_32k.py)

### xLLM 冷 64K 正式窗口达到时限

当前冷 64K 正式客户端在 5400 秒阶段上限返回 124，服务器原件记录 12 条正式满长输出，另有先前 16 条预热。正式资格回执缺失。原容器释放后按同机流程运行参考，随后由续测入口选择缺档。 [阶段原件摘要](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-64k-formal-timeout.json)

### SGLang 32K 真实 C4 Decode 两次图回放

rank 12 的目标步 8、native 257 满足纯 Decode 与本地 C4。沿同一请求 marker 内的两个 Ascend launch connection，唯一关联 Model ID 48 和 49。图设备活动分别为 247 和 2993 条，时间并集为 3.23032 和 38.18112 ms。较大图的 DispatchFFNCombine 40 次、覆盖 16.603 ms，单次中位 425.96 微秒，输入首维固定为 5。另有直接 launch flow 归属的 195 条动态活动，时间并集 3.0725 ms。上述测量覆盖一个诊断轮的指定 rank，图角色待源码或标注核对，不能按该轮推导端到端增益。 [设备归属回执](sglang-short-decode-device/sglang-short-decode-real-device-replay.json) · [图归属入口](sglang-short-decode-device/summarize_sglang_decode_graph_replay.py)

### DeepInfer packed 冷 32K 稳态正式

使用同机已核验 Triton 缓存，正式 C16 的 32 条请求均返回 1024 token，正式编译活动为零，设备八次归属采样均为任务独占。SQLite 独立核对得到 171.8183 token/s；同机 head32 为 116.7942，提升约 47.1%，同机 vLLM 参考为 369.0704。平均/P99 TTFT 为 22.288/44.760 秒、TPOT 为 67.8/141.1 ms/token。相同 packed 配方已接续其余三档。 [正式回执](deepinfer-packed-service/packed-32k-steady-qualified.json)

### SGLang 五行 FuseEP 的四设备对照

固定真实图采样中的 BF16/W8A8、H5120、I2304、25 本地专家、top-6 与 clamp10。四逻辑设备的真实 ACL Graph 中，本地和对端路由以及容量 120/1920 的输出、路由计数一致，耗时差异没有稳定方向。固定五行张量与远程路由，设置 0、1、5 个有效行，四 rank 中位数的中位数约为 0.187、0.274、0.681 ms，说明载荷变化仍能明显改变算子延迟。生产 EP16 仍需实测。 [设备与复算回执](sglang-decode-fused-ep-probe/fuseep-small-rows-route-capacity-and-active-device.json)

### DeepInfer packed 冷 64K 稳态正式

正式 C16 的 32 条请求完整返回 1024 token，无编译变化，独立 SQLite 复算为 102.1355 token/s。平均/P99 TTFT 42.959/85.833 秒，平均/P99 TPOT 110.7/206.2 ms/token。该机既有 vLLM 0.32.0rc1 参考为 215.9573 token/s。packed 的 128K 和 256K 顺序接续。 [冷 64K 资格回执](deepinfer-packed-service/packed-64k-steady-qualified.json)

### SGLang 小批 Decode 的专家分布与同批副本复用

四设备真机图在五行、实际路由 30 条每 rank 和对端流量相同的条件下，6/25 个活跃专家对应约 0.278/0.677 ms，结果逐位相同，专家计数验证通过。用当前实际 384→400 映射验证同批复用：无保护版在重复专家样本显著减少物理专家，也提高了某些样本的单发送方热点。保护版仅在单发送方最大目的 rank 计数未增加时合并，17 个非平凡样本接受、31 个因峰值增长保留原分配；五行热样本的中位物理专家数 14→9、单发送方峰值中位均为 5，混合样本未见同样下降。该范围是分离的单卡路由图与四设备 FuseEP，服务原配方继续保持。 [设备回执](sglang-decode-replica-reuse/expert-density-and-replica-device.json)

### DeepInfer packed 冷 128K 稳态正式

正式 C16 的 32 条请求均完整返回 1024 token，无编译变化。独立 SQLite 核对为 54.9294 token/s，平均/P99 TTFT 为 89.665/174.496 秒，平均/P99 TPOT 为 197.1/441.2 ms/token。下一档冷 256K 已接续。 [正式 128K 回执](deepinfer-packed-service/packed-128k-steady-qualified.json)

### xLLM 运行主机的 vLLM 同机四档参考

同一 910C 上的 vLLM 0.32.0rc1 完成 192 条预热和正式请求。独立 SQLite 审计的 32K/64K/128K/256K 正式输出为 345.4006/250.0639/146.88/69.7362 token/s。该配方实际配置 5 个 DSpark 草稿，运行镜像中的 proposer 采样量使用该参数。原 xLLM 短生成每轮 4 个提案，四提案同机配方已通过启动命令和就绪检查预检，排在当前缺档续测之后。 [四档参考回执](vllm-same-host-reference/vllm032rc1-same-host-four-tiers-verified.json) · [四提案预检](vllm-same-host-reference/four-proposal-reference-preflight.json)

### 同机原版参考启动修复

SGLang 首次启动在加载 FuseEP 原生库时退出。按原版计分运行包补齐 FuseEP 供应包、绑定及缺失的 10 个 A3 文件，保留原启动参数。固定 ARM64 镜像只读挂载回查 26 项文件指纹一致。准备脚本现纳入通过 Docker 环境变量引用的原生文件，预检记录摘要供复跑入口核对。DeepInfer 首次启动报告 ACL 507899 和 Resource_Busy，具体来源未确认。新队列在两个标记同时出现且尚未加载权重的情况下只重试一次。两项真机参考排在同机四提案 vLLM 之后。 [修复回执](matched-four-framework-standby-preflight/same-host-stock-reference-repair.json) · [二进制摘要](matched-four-framework-standby-preflight/sglang-stock-repaired-native.sha256)

### DeepInfer packed 四档正式与客户端时间线

冷 256K 的正式 C16 完成 32 条满长输出，冻结输入及零编译检查通过。SQLite 复算为 32.6006 token/s，平均 TTFT 为 175.504 秒，平均 TPOT 为 302.2 ms/token。packed 冷 32K/64K/128K/256K 为 171.8183/102.1355/54.9294/32.6006 token/s，既有同机五提案 vLLM 四档为 369.0704/215.9573/121.9227/66.0263 token/s。 [256K 正式回执](deepinfer-packed-service/packed-256k-steady-qualified.json) · [同机参考](deepinfer-pr285-vllm-standalone-four-tiers.json)

64K、128K 和 256K 中，保留逐请求从首 token 到结束的实际耗时，仅缩短首 token 前的等待，C16 理论上限分别为 144.64、65.89 和 41.64 token/s。256K 的 1005.13 秒墙时中，约 855.93 秒同时有请求等待首 token 和请求在流式输出。该客户端时间边界同时覆盖调度、模型执行与流式返回。能减少混跑期间干扰的 Prefill 改动也可能缩短首 token 后的耗时。 [SQLite 分解与上限](deepinfer-packed-service/packed-cold-long-client-window-comparison.json) · [复算入口](deepinfer-packed-service/compare_cold_client_windows.py)

在同一 910C 和已计分的 packed 运行包上启动冷 64K 双臂。两臂使用同一 ARM64 调度扩展和既有编译缓存种子，合并投票配置分别为 0 和 4。0 臂容器内已核实实际载入的扩展和配置。准备入口在两臂通过卡位申请前的检查，复现的启动包与正在执行的版本逐字节一致。正式吞吐和输出质量待测。 [启动回执](deepinfer-prefill-coalescing/packed-coalescing-64k-device-launch.json) · [准备入口](deepinfer-prefill-coalescing/stage_packed_coalescing_pair.sh) · [双臂运行入口](deepinfer-prefill-coalescing/run_packed_coalescing_pair.sh)

### SGLang 目标校验图的路由诊断

按固定镜像实际代码，在目标校验图中记录 FuseEP 的物理专家 ID 和有效行掩码，完成对应图回放后才取样。固定 ARM64 镜像的 CPU 夹具核对 40 层和每 rank 六次的采样上限，冷 32K/C16 的冻结输入验证通过。诊断按既有设备锁排在 DeepInfer 64K 对照之后。图上路由、设备耗时和端到端吞吐仍待核实。 [预检回执](sglang-decode-replica-reuse/decode-route-capture-preflight.json)

用实际 EP16 placement 构造的反例表明，即使单个发送端的峰值未增长，跨接收端合并仍可把全局接收峰值从 3 增到 4。只在同一接收端内合并，示例的每条发送链路负载保持一致，活动物理专家可从 2 降到 1。两者均在合成路由上验证。实际回放采样用于判断这种局部机会的频率，并为后续图时延实测筛选候选。 [放置反例](sglang-decode-replica-reuse/replica-guard-real-placement-fixture.json) · [离线复算入口](sglang-decode-replica-reuse/analyze_ep16_routes.py)

### DeepInfer 64K 调度控制臂与 xLLM 长档续测

DeepInfer packed 的 0 臂在同一扩展上通过冷 64K 正式，32 条满长、冻结输入、零编译。独立 SQLite 复算为 104.8383 token/s，平均 TTFT 47.508 秒，流式首 token 至结束均值 106.032 秒。原 packed 在该设备的同档为 102.1355 token/s。改为 4 次投票的候选臂已接续，其得分与输出质量待收。 [0 臂正式回执](deepinfer-prefill-coalescing/packed-coalescing-64k-arm0-qualified.json)

xLLM 重启后的首次冷 64K 预热完成 16 条满长输出，客户端耗时 2112.45 秒。窗口内 12 项 QK、PV 及 launcher 编译产物变化，计分入口保留本轮并重做预热。日志中 16 rank 的目标图捕获并集为 15.52 秒，占客户端墙时 0.73%。rank 0 的 target、draft、validation 累计分别为 1858.42、60.77、0.68 秒，计数涵盖的执行边界需要进一步拆解。旧缓存的组数据仍指向旧运行目录，PV 二进制不同且缺两份 launcher，当前续测继续使用本轮已生成的缓存。 [预热诊断](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-64k-recovery-compile-affected-warmup.json) · [复算入口](audit_xllm_compile_affected_warmup.py)

DeepInfer 的 4 臂完成同机冷 64K 正式。两臂各 16 条预热、32 条正式，输入、1024 输出和稳态均通过。相同调度扩展和缓存种子下，0/4 两臂输出吞吐为 104.8383 / 107.3190 token/s，平均 TTFT 为 47.508 / 43.029 秒，平均 TPOT 为 103.6 / 98.0 ms/token。单次观察到的吞吐差为 +2.37%，可重复性、输出质量及其他长度待验证。DeepInfer 退出后，SGLang EP16 路由诊断在同一节点取得设备锁并开始启动。 [双臂正式回执](deepinfer-prefill-coalescing/packed-coalescing-64k-qualified-pair.json)

SGLang 冷 32K/C16 诊断完成 32 条满长请求，留下 6 轮 96 个 EP16 路由文件。该运行时的全局模式字段为空。固定的目标校验图、实际本地模式和 graph key、跨 rank 时间重叠、每层 DP 有效行共同约束关联。按真实路由离线重放，单发送端限峰仍让 240 个层次窗口中的 31 个增加接收峰值。同接收端内合并保持流量，累计活跃物理专家从 14533 降至 14509，约 0.17%。当前保留原路由，后续优先测覆盖更大的关键路径。 [实机路由回执](sglang-decode-replica-reuse/ep16-actual-decode-route-distribution.json)

xLLM 的第二次冷 64K 预热通过 16 条满长、冻结输入、零前缀命中和零编译变化检查。正式阶段已于 09:49:11 UTC+08:00 开跑，尚无正式得分。 [第二次预热回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-64k-recovery-second-warmup-qualified.json)

### DeepInfer 所在节点的四提案 vLLM

在 DeepInfer 所在的 910C 上复用原 vLLM 镜像和已计分配方。实际启动参数仅将 DSpark 提案数由 5 改为 4，运行目录和容器名随隔离路径更新。32K、64K、128K、256K 的正式 32 条均通过，独立 SQLite 复算为 320.5675、238.7727、132.2746、75.2351 token/s。64K 首次正式检测到 8 项产物生成，保存原件后重测通过。 [四提案完整回执](vllm-same-host-reference/spec4-deepinfer-host-qualified-prefix.json)

### SGLang FuseEP 稀疏小批流水候选

在原 C4 Decode 样本的较大图中，已定位的 40 次 DispatchFFNCombine 共独占 16.603 ms，占 38.181 ms 设备活动并集的 43.5%。单独命名的通信算子共 1.009 ms，均与其他活动重叠。固定运行包中的 40 个 FuseEP 设备源文件与 DeepInfer 固定版本逐字节一致，旧 xLLM 供体有两份通信兼容头文件不同。新 xLLM 代码也使用相同的 128 行 GEMM tile 上限。实际 GEMM 调用使用尾块形状，不能把该上限当作每个专家实际计算的行数。 [设备覆盖与源码回执](sglang-short-decode-device/decode-graph-kernel-coverage-and-source.json)

原小批 EP16 目标图的六个回放中，11008/14533 个活动物理专家组只有 1–2 行，最大组为 25 行。当前按每个接收端 25 个本地专家在第 22 个之后通知 SwiGLU。用活动专家数作为负载代理，将候选分界提前到 5，可让更重分段的累计活动专家由 13967 降至 9843。有两段实际工作的接收端与层窗口由 540 增至 2698。源码候选只匹配已测的 W8A8、EP16、小批形状，已在原部署源校验并应用。算子重新构建、正确性和真机耗时仍待验证。 [分析与预检](sglang-decode-replica-reuse/fuseep-small-batch-epilogue-split-preflight.json) · [候选补丁](sglang-decode-replica-reuse/fuseep-small-batch-epilogue-split.patch)

原版与候选在同一 ARM64 CANN 9.2.1 镜像构建，均已生成算子包。离线构建先后遇到 makeself 和 JSON 源文件缺失，复用原成功构建的缓存后通过。两份包的 DispatchFFNCombine 导出符号一致，三个设备对象摘要均改变，解出的头文件与预期分界一致。已将两份包复制到 EP16 测试节点并校验。真机数值及速度对照待收。 [构建回执](sglang-decode-replica-reuse/fuseep-small-batch-epilogue-built-pair.json) · [构建入口](sglang-decode-replica-reuse/build_fuseep_epilogue_pair.sh)

两份包以 22、5、5、22 的顺序在同一 EP16 节点回放四个真实路由样本。每轮使用相同的合成隐藏状态、权重和路由概率。全部 16 rank 的 BF16 输出和专家计数逐位一致。按每次回放的最慢 rank 合并两轮，四个样本的时延差分别为 +8.97%、-4.31%、-0.39%、-7.02%。稀疏样本出现退化，部分较密样本有改善。生产继续使用原版。 [首次设备回放回执](sglang-decode-replica-reuse/fuseep-ep16-epilogue-abba-initial.json)

扩大为六个回放窗口、每个固定四层后，24 个样本的所有 BF16 输出与专家计数仍逐位一致。23 个样本的合并中位数下降，19 个样本在两组相邻对照中都下降。按全局有效行数 5、20、25、40 汇总，各组中位变化分别为 -2.82%、-5.49%、-4.40%、-4.43%。扩大后未复现初次稀疏样本的退化方向。回放仍使用合成权重与隐藏状态，下一步观察同模型正式吞吐。 [扩大样本回执](sglang-decode-replica-reuse/fuseep-ep16-epilogue-abba-wide.json)

已从原合格的双供体 SGLang 运行包重建冷 32K 整模两臂，启动配方归一化后仅算子包不同。两个阶段的冻结输入、权重控制和八条计分干命令均通过。整模入口在健康、冒烟和实际 provider 映射核对通过后才启动计分。控制器当前等待整机租约。 [整模预检回执](sglang-decode-replica-reuse/fuseep-epilogue-model-pair-preflight.json) · [整模入口](sglang-decode-replica-reuse/run_sglang_fuseep_model_pair.sh)

同负载的 xLLM 冷 32K 历史 9.1 包与当前 9.3 包分别测得 115.5281 和 8.9799 token/s。两者实际都回放目标 ACL 图，索引缓存、SWA、图预热、SDK 和源码有差异。当前冷 64K 正式的一个 20 秒只读窗口中，已处理的 Prefill 计数增加约 8192，生成与草稿轮计数未增加。该窗口支持优先核对当前 Prefill 期间的执行和等待，尚不能归因到单一参数。 [启动差异与计数](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-32k-profile-regression-current-window.json)

xLLM 当前 V4.1 分组缓存为 C1/C2 源层分配模型 dtype 的索引张量。历史快路径同时分配 INT8 索引与 FP16 scale，按该格式计费，使用候选块式 QLI V2 与 Sparse MLA。旧版专用 OpAPI 在当前 ARM64 CANN 9.3 镜像能解析相应入口，旧完整 Torch 扩展因缺少 SetExecConfig 无法加载。已提取原 QLI/MLA 两份绑定源码重编译为独立扩展，在同一 Python 进程和当前扩展共同载入并核对 schema。真机单卡探针等待资源，尚未修改现行整模。 [ABI 与构建回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-cann93-attention-bridge-abi.json)

SGLang 整模首轮因新包 API 库不在原固定指纹中停在模型就绪前。用两份 EP16 已通过包的共同 API 库指纹重新固定，并在容器核对三个设备对象。控制臂映射覆盖 16 个进程，冷 32K 正式独立复算为 386.998 token/s。候选臂已通过就绪和 provider 核对，正式数据待收。 [重试与控制臂回执](sglang-decode-replica-reuse/fuseep-epilogue-model-pair-provider-pin-retry.json)

同机 32K 两臂均正式通过，16 个进程映射预期 API 库，实际三个设备对象均与各自包一致。输出吞吐从 386.9980 升至 398.7703 token/s，单轮对照 +3.04%。平均 TTFT 7177.9→7150.2 ms，平均 TPOT 30.4→30.5 ms/token，P99 TPOT 下降 13.84%。客户端纯流式区间缩短 3.81 秒，同时有等待首 token 和流式输出的区间增加 1.31 秒。两臂通过合格预热时的吞吐有差异，稳定收益、其他长度与模型质量仍待复验。 [两臂原始资格与独立 SQLite 复算](sglang-decode-replica-reuse/fuseep-epilogue-model-pair-32k-qualified.json)

新版 xLLM 的冷 64K 正式完成 32 条满长输出，冻结输入、零前缀命中、零编译，以及 189 个设备归属样本通过。独立 SQLite 为 5.4940 token/s，平均 TTFT 为 546.577 秒，平均 TPOT 为 2329.5 ms/token。客户端 5964.36 秒墙时中，等待首 token 与流式输出并存 4651.84 秒。同口径旧版本的已测值为 93.8962 token/s，当前 128K 已进入预热。 [64K 正式及归属回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-64k-recovery-formal-qualified.json)

独立 Torch 绑定在 910C/CANN 9.3 下完成 INT8 QLI V2 的单卡校验。首轮缺原包单独注册的 AiCPU vendor，恢复后 C1 和 C2 两个 768-key 样本均选对全部 512 个键。Sparse MLA 在单窗口和 5 行压缩样本中仍于设备启动时报告 blockDim=0，压缩样本已生成 14 个非零的元数据字。当前设备结论覆盖 QLI V2 的两项确定性输入，MLA 与整模接入继续验证。 [设备回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-cann93-qli-and-mla-device.json)

### xLLM 分组 INT8 QLI 候选与长上下文进度

当前 xLLM 的 C1/C2 分组 INT8 索引候选包含源层索引与 FP16 scale 分配、容量估算、QLI V2 请求元数据和候选块传递。固定 A3 镜像中的四组 CPU 对照通过。已用原编译命令生成三个 C++ 对象，并逐字节重现计分引擎后接入这些对象，保留原 ACL scheduler。两种宿主映射均在设备初始化阶段退出，设备上的整合路径仍待验证。[补丁与编译回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli/qualification.json)

CANN 9.3 已生成 QLI V2 和两个 Sparse MLA 设备对象。首次安装流程因 QLI 元数据宿主编译缺少 SDK 头文件退出。补入实际存在的 SDK 头文件目录后，仅重编宿主目标并安装，三个设备对象的摘要保持一致。已核对两个 vendor 和八个 ACLNN 导出。新版包已排队做实机复测。[打包回执](xllm-colocated-dp-budget/dp-prefill-deferral/long-phase-recovery/v41-attention-provider/host-pack-receipt.json)

计分中的 xLLM 已完成冷 128K 的 16 条预热，输入、前缀与编译检查通过，32 条正式已开始。SGLang split 22 对照臂的冷 64K/128K/256K 正式已通过，输出分别为 247.46/158.7379/101.3642 token/s。split 5 已接续，尚无可比结果。[首臂回执](sglang-decode-replica-reuse/fuseep-long-split22-accepted-prefix.json)[xLLM 预热回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli/xllm-v41-128k-warmup-qualified.json) [SGLang 对照入口](sglang-decode-replica-reuse/run_sglang_fuseep_model_pair.sh)

### DeepInfer 混跑阶段的 Prefill 预算

按正式请求的 SQLite 时间边界读四个驱动 rank 的日志。纯 Decode 活跃窗口中，设备前向均值约 55–58 ms。混跑窗口中，本地 Decode 步间隔约 427–1134 ms，包含等待和其他 rank 的工作。先以调度候选检验这些等待能否减少。候选复用现有投票，在有活跃 Decode 时限制当轮 Prefill，下一轮让出一个 Decode 步。四 rank CPU 夹具验证了单组和全组活跃时的步型、预算与恢复。冷 64K 同扩展双臂已通过预检，等待先行作业释放资源。[计时、编译与调度回执](deepinfer-packed-service/mixed-prefill-budget/mixed-prefill-budget-evidence.json)

### FuseEP 64K 对照与逐请求输出

冷 64K split 22→5 的正式吞吐经独立 SQLite 复算为 247.46→265.0129 token/s。P99 TTFT 上升 8.47%，P99 TPOT 下降 8.75%。客户端仅流式输出区间缩短 9.47 秒，混跑区间增加 0.66 秒。[64K 两臂回执](sglang-decode-replica-reuse/fuseep-epilogue-model-pair-64k-qualified.json)

冷 32K 和 64K 各按 data_id 和输入摘要匹配 32 个正确长度的响应，两档完整流式文本都为 0/32 相同。冷 32K 的两臂采样配置完全一致，四条 16-token 冒烟逐条相同。已排队按相同 split 5、镜像、输入、并发和长度复跑冷 32K。输出重复性与任务准确性仍待核对。[32K 逐请求回执](sglang-decode-replica-reuse/fuseep-epilogue-model-pair-32k-output-text.json) [同算子包复跑验证](sglang-decode-replica-reuse/check_fuseep_same_provider_repeat.py)

### xLLM 分组 INT8 对齐实际 ACL 引擎

旧原型的容量估算和存储对象来自较早源码，且未覆盖四提案入口的 `auto` 限制。新候选逐项匹配实际 ACL 的源码与测量配方，保留 DSpark 草稿的 SWA 布局。四个对象已编译，原引擎按摘要复现后重链接，CLI 与 CPU 索引夹具通过。原 vendor 和新 CANN 9.3 vendor 已在同一 CPU 进程加载，解析到了原生 QLI/MLA。16 rank 启动参数干跑通过，26 个运行文件核验通过。完整模型和设备端索引仍待验证。[计分引擎对齐回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/measured-acl-qualification.json)

冷 128K FuseEP 两臂的独立复算为 158.7379→165.6356 token/s（+4.35%）。P99 TTFT 和 TPOT 分别下降 9.03% 和 15.96%。配对的 32 条完整流式文本有 2 条相同。[128K 两臂回执](sglang-decode-replica-reuse/fuseep-epilogue-model-pair-128k-qualified.json)

### 长档完整对照与 xLLM 设备夹具修订

SGLang split 22/5 的 64K、128K、256K 各档通过正式两臂的独立审计，总计 288 条预热和正式请求。256K 吞吐 101.3642→100.6598 token/s（−0.69%），P99 TPOT 下降 10.38%，均值 TPOT 上升 7.13%。这档完整输出为 1/32 相同。相同 provider 的冷 32K 复跑仍待完成。[长档审计回执](sglang-decode-replica-reuse/fuseep-epilogue-model-pair-long-verified.json)

xLLM 单卡 QLI 失败的最早错误是候选块大小 64，原生算子要求 8。新 CANN 9.3 provider 的 QLI mode 3 通过 C1/C2 单步精确 Top-512；Sparse MLA 的最早错误是夹具未传必要的 sinks。已按实际 1017 配置更正 QLI 夹具，并补充了每头负 sink logit，正确夹具的设备结果待收。实际原生 Options 与 CPU 存储夹具确认了 ACL 准入、INT8 与 FP16 scales 的目标层分配及草稿 SWA 布局。[设备报错与修订回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/corrected-attention-probe-evidence.json)

### xLLM 原生索引跨层传递与 DeepInfer 双臂审计

实际 Python 层入口检查复现了原生 QLI 没发布 Top-K 的问题，复用层随后读不到共享结果。补齐写回后，C1/C2 在等宽和混合宽度的源层、重索引层与复用层四组对照通过。运行包已更新，原生 C++ 引擎摘要保持一致。新补丁使用计分 ACL 前置源码。[跨层夹具和运行包回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/measured-qli-reuse-evidence.json)

当前 xLLM 冷 128K 正式期间，rank 0 的单个 20 秒只读窗口约增加 8190 个已处理输入 token。生成和草稿计数未增长，正式结果待原作业回执。[计数窗口](xllm-colocated-dp-budget/dp-prefill-deferral/long-phase-recovery/xllm-v41-formal128-live-counters.json)

DeepInfer 冷 64K 的双臂审计覆盖实际调度扩展、预算、冻结数据、SQLite 客户端时间和资源归属。旧 packed 正式原件的试读复算为 102.1355 token/s，32 条输出可逐一配对。新双臂仍在采集。[审计入口](deepinfer-packed-service/mixed-prefill-budget/audit_mixed_prefill_budget_pair.py)

### DeepInfer 64K 对照臂及 xLLM 真实模型容量估算

预算 0 的 DeepInfer 冷 64K 对照臂通过 16 条预热和 32 条正式，独立 SQLite 复算 103.5316 token/s。均值/P99 TTFT 46.869/87.853 秒，均值/P99 TPOT 106.1/222.0 ms。预算 4096 的结果待收。[对照臂回执](deepinfer-packed-service/mixed-prefill-budget/deepinfer-mixed-budget-arm0-64k-qualified.json)

xLLM 以实际 1017 配置与计分引擎的 6308233216-byte KV 预算复算。现用 BF16 索引的每 rank 压缩容量 1353472 与记录吻合。同一预算下，INT8 估算为 1501440，若将草稿固定缓存也计入该预算，则为 1461760，两者均高于五条 256K 请求所需的 1315860。正式 INT8 运行的容量与性能待真机确认。[容量推算](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/measured-grouped-capacity-projection.json)

### SGLang 256K 虚拟页对照的收益边界

现有仅 Engram 候选距临时墙时目标约 78.82 秒，需缩短正式批次 26.80%。单个末段 8192-token Prefill 设备窗口的 QLI 活动并集为 166.63 ms，占该窗口设备活动并集约 20.02%。该比例只覆盖所采设备窗口。[256K 前后设备窗口](sglang-256k-prefill-window-pair.json)

原生虚拟页的合成 2048 行夹具逐值通过末端排序。单次含页表准备、评分和回映射耗时 22.62 ms，原路径 24.77 ms。如果在一次实际前向内由多个调用共享同一次准备，才有机会扩大算子级收益。已将此前因等卡退出的 C16/256K 实际对照重新排入原双锁队列，验证 C1 最后一段的 Top-K 和复用计数。[计算与条件](virtual-service/sglang-256k-virtual-qli-budget.json) [设备对照入口](virtual-service/queue_sglang_qli_virtual_service.sh)

### DeepInfer 4096 编译产物与备用单卡入口

预算 4096 首轮冷 64K 的 16 条预热均通过输入和时间检查，检测到 120 个编译产物变动，稳态验收未通过。重跑入口沿用现有计分规则，等待原控制器退出后检查编译排除原因，使用同一预算臂自己的编译缓存。仅恢复实验臂，保留已合格的预算 0。恢复的两次实际运行分别按 SQLite、冻结输入及设备归属审计。[重跑预检](deepinfer-packed-service/mixed-prefill-budget/deepinfer-4096-compile-recovery-preflight.json) [接续入口](deepinfer-packed-service/mixed-prefill-budget/recover_compiled_mixed_budget_arm.sh)

xLLM 原生探针的备用入口按既有非零逻辑卡成功记录复用 login shell 与同一驱动版本。重新划定逻辑设备范围由实际物理资源和原双锁决定。当前备用探针保护租约尚未取得。[备用探针入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/compose_corrected_attention_probe.py)

预算 4096 的冷 64K 实验臂原整轮退出 1，原因仍是预热编译。该臂随后的正式 32 条均完成，正式窗口无新编译。只对该段独立复算，预算 0→4096 为 103.5316→90.9876 token/s（−12.12%），混跑客户端墙时增加 35.08 秒。真实输入匹配的 32 条完整文本有 1 条相同。该结果保留为诊断，种子缓存重跑的验收进程仍待机位。[正式窗口诊断](deepinfer-packed-service/mixed-prefill-budget/deepinfer-4096-formal-only-diagnostic.json)

### xLLM 原生调用见证与备用设备映射

更新后的 INT8 运行包首次看到 C1/C2 的 native QLI 调用时按 rank 记录数据类型、行数和候选块大小。计分脚本在完成原有验收后检查实际引擎、16 个 rank 参数、两种压缩比率和三个 provider 文件摘要。对照臂核对仍为 auto，且没有原生 INT8 调用标记。实际 Python 入口的四组 CPU 夹具通过，空调用回执和无效 provider 摘要被拒绝。整模指标仍待在 910C 检验。[调用见证回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/native-witness/native-witness-package.json)

非零逻辑卡 10 备用探针已取得物理 5 的双锁并实际起容器。QLI 与 MLA 两个进程均在 TorchNPU 可见设备检查退出，未运行算子。主节点物理 0 的原修正夹具仍等待原有资源队列。

### xLLM 原生设备通过与 SGLang 同包重复

CANN 9.3 的修正夹具已在 910C 物理/逻辑 0 通过。分组 QLI 的 C1/C2 与等宽、混合宽度组合中，源层和消费层的因果 Top-K 逐值一致。Sparse MLA 的五行验证夹具在 1536 行上下文和 768 行压缩缓存中输出逐值一致。新 INT8 整模四档已排在原计分节点的当前 xLLM 和同机参考之后。[设备及四档入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/native-witness/corrected-attention-device-pass.json)

相同 split 5、归一化启动参数和实际 provider 的冷 32K 吞吐为 398.7703→396.3540 token/s，完整文本仍是 0/32 相同。四个短冒烟返回中有 2 个文本相同。这个结果确认相同配置下也存在输出波动，任务准确性另用有标准答案的固定检索。四个长度各 16 个检索输入已经用实际 tokenizer 验证，尚无模型得分。[同包复跑](sglang-decode-replica-reuse/fuseep-split5-32k-repeat-verified.json) [长档质量输入](deepinfer-packed-service/long-retrieval-quality-inputs-verified.json)

### xLLM 长 Prefill 的原生 MLA 候选

原生 QLI 后续的参考 attention 仍有压缩缓存展开。独立候选为 eager Prefill 保留原始压缩键索引，将当前 chunk 和可见滑窗历史打包成页后调用原生 MLA，仍在注意力返回后写回环形缓存。四组 CPU 对照复核了滑窗跨页、C1/C2 的原始索引与同一次前向缓存元数据复用。非恒定输入的 FP32 参考夹具已通过 CPU 页布局检查，正等待真机差分。已排队的 INT8 四档未启用该候选。[打包和调用回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/native-prefill-mla/native-prefill-mla-qualification.json)

### DeepInfer 冷 64K 混跑预算完成验收

同一 910C、模型、镜像和原生扩展，固定 64K 输入、1024 输出、C16 和 8192 名义 Prefill 预算，仅比较有活跃 Decode 时的额外限制 0 与 4096。4096 重跑使用该臂自己的种子缓存。两臂各 16 条预热和 32 条正式完成，均无编译活动，正式设备归属 25 个样本均为任务使用。SQLite 从第一条请求开始到最后一条结束复算输出吞吐为 103.5316→92.8654 token/s（−10.30%）。平均 TTFT 46.869→46.622 秒，P99 TTFT 87.853→92.495 秒，平均 TPOT 106.1→121.3 ms/token，P99 TPOT 222.0→227.8 ms/token。保留预算 0。

客户端同时存在待首 token 和流式输出的请求的墙时为 261.17→295.69 秒。抽样的混跑 Decode 步平均从 680.73 降到 642.06 毫秒，记录的混跑 rank 窗从 12 增到 20。现有计数只覆盖抽样窗口，无法量化完整批次各阶段的因果贡献。预算 0 按其首 token 后逐请求跨度和 C16 计算，批次即使消除全部首 token 前等待仍至少需 234.86 秒。同节点四提案 vLLM 在 238.7727 token/s 对应 137.24 秒，需同时缩短流式阶段。双臂为一次顺序配对，32 个相同输入中完整输出文本有 1 条相同，固定答案质量待测。[双臂独立审计](deepinfer-packed-service/mixed-prefill-budget/deepinfer-4096-recovered-pair-64k.json) [同机四提案参考](vllm-same-host-reference/spec4-deepinfer-host-qualified-prefix.json)

### 长上下文设备差分

SGLang 256K/C16 虚拟页诊断已在 910C 启动，rank 4 的 C1 分区首次 2048 行调用在本地因果边界 256000 得到与原路径不同的最终 Top-K，未发生页准备复用。保护逻辑退出，客户端收到 HTTP 500，无可计分结果。新诊断记录至多四个失配行的页索引和候选块回映射一致性、因果可见性和 Top-K 差异计数，保留原有逐值保护。CPU 三组计数夹具通过，真实输入回放已沿双锁启动。[实际失败回执](virtual-service/sglang-256k-virtual-qli-device-mismatch.json)

xLLM CANN 9.3 同一原生 Sparse MLA 设备包在 C1、C2 的 [1,1] 均通过原限定误差。对相同的 [3,5] 输入，C1 有 5 个元素、C2 有 221 个元素超差。显式移除因果边界外的压缩索引后两组超差计数相同。逐 query 调用分别出现 85 和 18 个元素超差。这个对照揭示误差受调用形状影响，尚无法判定具体算子环节。保持现有整模注意力路径，原生候选未进入计分。[设备差分原件](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/native-prefill-mla/native-prefill-mla-device-diagnostic.jsonl)

同一 256K 诊断回放再次退出。rank 7 的 2048 行 C1 调用只有一行不同。该行位置与计划的因果边界一致，比较的物理页和候选块回映射无差异。两路各有 512 个合法索引，相互各多出一个。两次失配均发生在复用前，保留固定的原生 QLI 路径。算分精度和同分位置的选取待区分。[复跑原件索引](virtual-service/sglang-256k-virtual-qli-device-mismatch.json)

### 固定答案检索与 xLLM 验证图分页范围

SGLang 的 FuseEP split 22/5 使用计分时的两套启动参数和 provider，对相同的四档 token ID 输入做固定答案检索。每档 16 个 C16 实际请求，生成上限 64 token，另有 2 个短正控。每个长度均核对两臂输入摘要、模型、镜像和 16 个 worker 实际映射的 provider。运行目录由原测量清单重建，保留原模型挂载。快照、历史映射回执和结果不复制。该回放用于检查任务准确性，吞吐仍沿原 AISBench 口径。[检索运行入口](sglang-decode-replica-reuse/run_sglang_retrieval_quality_pair.sh) [双臂审计](sglang-decode-replica-reuse/audit_sglang_retrieval_quality.py)

xLLM 已核对当前实跑 DSA 图的容量来自全局 KV 长度和 2048-token 的容量桶，旧日志中的 0 来自另一条元数据路径。已有 C1/34816 单卡回执，其他短中档部分 C1/C2 容量仍走完整 KV 展开。新增隔离探针同时比较 5 行、4 请求槽中单条及四条活跃，覆盖 C1/67584、C2/17408、33792、66560。首台备用设备在可见设备检查退出，已在此前通过单卡验证的物理卡上排队。现有计分路径保持原门限。[容量依据及待测矩阵](xllm-v41-csa2-verify-bucket-grid-preflight.json) [设备入口](probe_xllm_csa2_short_verify.py)

### xLLM 冷 128K 与 SGLang 首臂检索回执

CANN 9.3 xLLM 当前引擎完成冷 128K、1024 输出、C16。16 条预热和 32 条正式均匹配冻结数据，前缀命中为零，未检测到编译活动，337 个正式归属样本均为 16 个任务进程。独立 SQLite 复算 3.0634 token/s，平均/P99 TTFT 为 1040.65/2538.24 秒，平均/P99 TPOT 为 4163.0/8732.8 ms/token。按相同边界排序后的服务端与客户端结束时刻最大差约 6.45 ms。真实投机接受率 61.66%，客户端同时等待首 token 和流式输出的区间约 9059.84 秒，后者是客户端活动划分。256K 预热已启动。[正式证据与原始摘要](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-128k-formal-qualified.json)

SGLang split 22 的 32/64/128/256K 固定答案检索各为 16/16 正确，四档共八个短正控均正确，模型和 16 个实际映射 provider 的进程已核对。split 5 在相同环境单独启动，成对准确性仍待完整对照。[split 22 检索回执](sglang-decode-replica-reuse/sglang-split22-retrieval-quality-first-arm.json)

### SGLang 固定检索对照与 xLLM 两条设备注意力路径

SGLang split 22/5 在同一模型、镜像、C16 和匹配的启动参数下完成 32/64/128/256K 固定答案检索。每档两臂各 16/16 条正确、短正控各 2/2，64 对响应摘要均一致，计分用 1024-token 自由生成的完整文本波动仍是独立结果。当前证据覆盖这一固定检索集。[双臂实机回执](sglang-decode-replica-reuse/sglang-fuseep-retrieval-4tier-audited.json)

xLLM 逐值对照在 910C 物理/逻辑 0 完成。C1/34816 的四槽中位图回放约 6.04→3.74 ms，C1/67584 为 13.19→3.72 ms。C2/17408、33792、66560 分别约 3.85→3.74、5.86→3.77、12.69→3.73 ms。十组包括一条活跃与四条活跃，换页重放最大 BF16 绝对差 0.000244141。按这五个容量桶启用可选入口，限定图内四请求槽与每槽五行，保持原大容量路径。18 组门限夹具、现有 engine 和 provider 组包校验通过。已排队在同机原分组 INT8 四档后对照 32/64/128K，整模收益待测。[单卡实测](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/paged-verify-buckets/xllm-v41-csa2-verify-bucket-grid-audited.json) [候选组包](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/paged-verify-buckets/paged-verify-rollout-preflight.json)

独立的原生 Sparse MLA 长 Prefill 候选在零 query 的标记检查中出现异常，对原页表和原形状把 SWA 与压缩缓存一并清零后，C1 [3,5] 仍有 32 个非零元素，C2 [1,1] 和 [3,5] 分别有 16、176 个。在同一设备恢复缓存后每组标记完全复现。零缓存条件下无可贡献的 value，记录当前 operator 的反例并保持关闭。具体设备环节待定位。[零缓存诊断原件](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/native-prefill-mla/native-prefill-mla-zero-support-audited.json)

xLLM 分组 INT8 加分页已在另一台 910C 启动四档。该节点此前完成同口径的四提案 vLLM 和 packed DeepInfer。接续核对了基线包 1787 项、142 个模型分片、八份冻结输入以及与主节点逐字节一致的 AISBench 入口。修正量化索引、Git 松散对象检查、嵌套只读挂载和 Engram sidecar 回执后，16 个 rank 已启动并加载模型。当前仍待短生成和实际性能。[运行包与启动回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/paged-verify-buckets/paged-verify-rollout-preflight.json)

### xLLM 原生桥接加载修复与 DeepInfer Prefill 设备约束

xLLM 同机候选在 16 rank 的实际 KV 容量均达到 1501440 token，首次生成时每个 rank 都报告 `flagfile` 重复注册，客户端在 180 秒退出。原桥接库经 glog 引入动态 gflags，而引擎已有自己的静态 gflags。用同一 Python 3.12、固定 CANN 镜像和实际静态归档复现旧绑定退出 1。将桥接错误检查改用 Torch 后移除 glog 依赖，新绑定同进程通过注册并解析了四个算子接口。C++ 引擎和原生设备 provider 保留原样。两个已组包的候选队列已更换修复版桥接，同机整模正在复验。[设备启动与 CPU 复现回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/native-witness/bridge-without-glog/repaired-bridge-evidence.json)

DeepInfer packed Prefill 现有五段分别复制查询并做归一化合并。尝试用单个 native 请求直接覆盖 640 个有效键时，固定 provider 分别拒绝超过 127 的窗口参数与 dense 无掩码模式。新候选保留原 128-token 滑窗，将前段通过 ratio-1 压缩显式索引送入同一次 MLA。保留原索引顺序、重复项、可见性和空行语义。四个 CPU 几何夹具通过，真实设备与端到端待测。[实机限制与候选入口](deepinfer-packed-service/one-query-prefill/one-query-prefill-preflight.json)

同机修复版已在 910C 返回 16-token 短请求。16 个 rank 均发生目标 ACLGraph 重放及原生 INT8 QLI 调用，实际覆盖 C1 与 C2。服务端记录 9 轮、每轮 4 个提案。KV 容量 1501440 token/rank。冷 32K 已进入预热，当前短用例未覆盖新增分页桶，整模吞吐待收。[实机生成和 QLI 回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/native-witness/bridge-without-glog/repaired-bridge-live-smoke.json)

候选冷 32K C16 正常进入分页验证。实跑 16 个 rank 均观察到每槽五行、四请求槽的 C1/34816 和 C2/17408 两种分页桶。当前仍在预热，待完整的客户端稳态和正式回执。[实际分页调用](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/native-witness/bridge-without-glog/repaired-bridge-warmup-paged.json)

### xLLM 冷 32K 预热和两条 Prefill 诊断

分组 INT8 加分页候选冷 32K 的首轮预热完成 16/16，实际冻结输入和零前缀均通过。客户端原始时间跨度 900.16 秒，12 个编译产物发生变化，控制器保留原件并自动重新预热。当前正式吞吐待收。已设置同一结果目录的原始 SQLite 审计。[预热及诊断摘要](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/warmup32-and-prefill-recovery.json)

同一节点的历史 CANN 9.1 xLLM 包源码包含原生分页 SWA 和压缩 MLA 路径。当前候选的原生 MLA 有零缓存反例，因此保留现有参考 Prefill。已编译精确的输出缓冲区初始化变体，用零值和固定非零值区分部分未写入输出与上游错误。另一条共享 KV 的 BF16 fused Prefill 在 CPU 通过掩码、空行和有无 sink 对照，备用设备使用现有 Ascend Runtime 与显式设备挂载都在 HAL 枚举阶段退出。两条均无新设备成绩。[输出缓冲探针](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/prepare_native_mla_output_probe.py) [共享 KV 探针](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/probe_xllm_shared_kv_prefill.py)

### xLLM 第二次预热故障与共享 KV Prefill 真机结果

分组 INT8 的冷 32K 第二次预热在图执行中退出。设备原始 PLOG 中最先定位到 `XllmKernelQuantLightningIndexerV2Va`，随后出现流错误和进程归属变化。用实际绑定做 C1/C2 单卡图回放，完整、部分、空槽及补回并换页表均通过有效查询的 eager 对照，尚未复现整模故障，分组 INT8 路径仍需归因。[第二次预热原件与边界](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/warmup-replay-fault-and-shared-prefill-rollout.json)

共享 KV 的 BF16 fused attention 在相同可见性和 sink 下通过四组 910C 实机对照。C2 的 8192 行、16384 压缩键从 181.16 降到 66.40 ms，最大 BF16 差 0.000244141，额外峰值约增 38 MiB。四组最大 BF16 差 0.001953125，当前为算子级。保持已存在的 Triton 快路，只在核验的 dense 几何接入。带分页的新候选已在相同参考主机用 auto 索引类型启动，独立于原生 INT8 排查，整模短请求与正式吞吐待收。[设备对照](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/qli-replay-and-shared-kv-device.json)

DeepInfer C1 前缀与滑窗合并候选已在可用逻辑设备运行到 SparseFlashMla tiling 并收到 EZ1008，继续使用现有 packed 路径。[设备回执索引](deepinfer-packed-service/one-query-prefill/one-query-prefill-preflight.json)

新 xLLM 组合已确认 16 个 rank 均使用 auto 索引，目标图重放通过。短请求返回 16 token，共 9 轮四提案。冷 32K 预热开始，现场首次观测一个 DP 组的四个 rank 均调用共享 KV 的 C2/8192-query/4096-key 形状。正式审计已接续，未发布性能结论。[实机入口与形状见证](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-live-witness.json)

### DeepInfer 页输出融合与 xLLM 图复用对照补充

DeepInfer 原 packed Prefill 继续调用已验证的五页 MLA。新的可选归并把页输出掩码、BF16 转换、加权和写回合并到一个 kernel，并沿用原 FP32 归一化。完整 64 行块省去两个各约 40 MiB 的 FP32 中间张量。CPU 索引夹具验证了被屏蔽的 NaN 页与空行结果，实际设备耗时和数值仍待对照。[开发与预检](deepinfer-packed-service/fused-page-merge/packed-fused-page-merge-preflight.json)

xLLM 原生 QLI 初次单卡回放未复现整模故障。扩展对照在同一图重放前插入 8192-token eager Prefill，并改写共享的 INT8 KV 行及其尺度，再复验 C1/C2 的页表更新与空槽。原单卡对照保留，扩展用例已排入设备租约。auto 索引及共享 KV 配方继续原计分队列，两者按各自的运行版本独立留证。[扩展设备入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/probe_native_qli_graph_replay.py)

### 备用 910C 的容器设备枚举

两台备用节点分别显示 3 张与 7 张物理卡无运行进程。选取后一台沿双锁以单逻辑设备、同物理卡双逻辑设备、显式设备及驱动挂载做归并组件预检。宿主 `drvGetDevNum` 成功返回 16，两个容器入口均返回 87 和 0 个设备，安装头文件定义为 `DRV_ERROR_RESOURCE_OCCUPIED`。读到数个已有运行容器声明了全部逻辑设备可见。已释放诊断租约，原机型的 DeepInfer 对照保留，组件尚未执行。[设备枚举原件索引](deepinfer-packed-service/fused-page-merge/merge-portability-hal-evidence.json)

xLLM 共享 KV 的 cold 32K 预热期间，全部输入计数达到 524299 后采样约 20 秒。该窗口没有新增输入，rank 0 的 56 轮草稿对应目标推理计时计数增加 17.95 秒、草稿约 1.75 秒。按同一进程的计数折算，约为每轮 320.54 和 31.26 ms。计数包含实际设备和执行等待，尚未分摊到 QLI、MLA 或通信，未作为端到端吞吐。该证据把后续归因重点放在目标验证段。[进程计数器原件](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-decode-window.json)

### 官方镜像复核与冷 32K 预热

12 月 7 日重新核对 Quay 的 `latest-a3-arm64` 清单与配置文件摘要。当前标签与本轮导入的 ARM64/CANN 9.3.0 镜像一致。910C 四提案实测使用基于该镜像构建并适配 Eco-Tech W8A8 的引擎。[镜像复核](xllm-a3-official-image-20261207.json)

共享 KV 的首轮冷 32K 预热 16/16 完成且冻结输入、C16、1024 输出、零前缀通过。SQLite 耗时 1920.34 秒，新增 12 个 Triton 文件，排除该轮计分。同一运行版本的缓存副本已在独立目录核对全部 12 个文件和两个组索引，异索引模式拒绝复用。线上服务尚未消费该副本。[预热回执与缓存核对](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-warmup32-and-triton-seed.json)

原 INT8 第二次预热的 16 个 rank 均命中 `0x43030202`，即 INT8 查询和键、INT32 输出、TND 查询、PA_BBND 键的分页变体。SGLang 的异构参考实现也执行过这一变体，两个设备对象摘要不同。新桥接通过四个 C 接口签名核对，并在固定 CANN 9.3.0 镜像中通过编译和嵌入式 Python 3.12 符号加载。保留原 MLA 路径。设备回放和故障原因待核对。[变体证据](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/failed-qli-variant-and-reference.json) [参考桥接 CPU 回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/qli-reference-provider-cpu.json)

原固定物理卡的 eager 插入探针等卡超时。同机选到一张通过双锁和空闲快照的物理卡后，两个 QLI 实现进入同容器配对入口。TorchNPU 在分配设备张量前报告 HAL 枚举失败，未执行图回放。设备端差分仍待可验证的设备入口。[同卡配对预检](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/qli-provider-pair-device-preflight.json)

### 共享 KV 冷 32K 第二次预热与目标验证计时

第二次预热通过冻结输入、16 条满长、零前缀命中、零新增编译审计。SQLite 窗口 1496.01 秒，正式冷 32K 已开始。该回执的 10.9518 token/s 属于预热。[第二轮预热审计](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-second-warmup32-verified.json)

此前的 `speculative_num_drafts_total` 分母按源码是各次验证中参与的请求数之和。320.54 ms 是目标计时计数按该请求行分摊的值，实际图回放次数未知。第二次预热有 24.02 秒无新增输入的四次 rank 0 快照，目标计时增加 20.70 秒，草稿增加 2.007 秒，验证请求增加 10 行。通用 model 计时始终为零，源码在 `NO_SYNC` 时提前返回。已核对与当前构建对应的源码及调度与 KV 缓存变更，尚待真实设备时间线分辨 QLI、MLA、MoE 和通信。[原始计数与源码口径](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-rank0-model-counter-boundary.json)

独立 profile 入口复用已测共享 KV 运行包、四提案和冷 32K 固定输入。实际发出 16 个诊断请求，全部开始流式返回且运行计数证明全量 Prefill 和零前缀时开启 Ascend 采集。CPU 预检验证了入口摘要和请求边界，设备诊断排在正在运行的四档计分之后，未采到设备 trace。该入口没有 AISBench 计分步骤。[诊断入口预检](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-short-ascend-decode-profile-preflight.json)

### C1 虚拟页差异的 QLI token 归并对照

大档服务诊断的首处差异发生在原始候选域内。按当前真机 QLI 的构建配方重建，设备对象和元数据与实测原包逐字节一致。同一设备源码的候选块归并已用纯 V 管线整数回写规避跨流水线依赖，token 归并仍用通用回写。新候选仅在 mode 2 的 token 归并沿用现有位精确整数回写。固定 CANN 9.2.0 编译已通过，元数据仅变化对象摘要。原节点未通过 TorchNPU 枚举，独立备用节点的同卡两臂和 DeepInfer 页归并各在标准双锁下排队。[构建及设备预检](virtual-service/qli-token-merge/qli-token-merge-build-and-device-preflight.json)

原 910C 设备路径不返回 QLI 分数。对已定位的不同 token，新增小范围诊断采用源代码的 FP16 中间量和宽精度累加，报告候选切分附近的参考分数以及半精度次正规数条件。CPU 夹具覆盖确切平分、分数差异和负点积。原逐值保护仍有效，端到端影响待真实 trace。[分数诊断补丁](virtual-service/qli-token-merge/qli-virtual-score-margin.patch)

### xLLM 原候选冷 256K 进入正式计分

同一 ARM64/CANN 9.3.0 镜像、引擎和四提案配置下，冷 256K 预热 16/16 条完整生成 1024 token，冻结输入和零前缀核对通过，未出现编译产物或编译日志变化。SQLite 计时 9462.56 秒。18:00:57 +08:00 开始正式计分，1.7315 token/s 属于预热。[正式开始时的预热回执](xllm-colocated-dp-budget/dp-prefill-deferral/xllm-v41-256k-warmup-qualified.json)

### QLI 精确平分对照和 DeepInfer 页融合归并

同卡测试中，三组普通合成输入的原生与虚拟布局 Top-K 全部逐值相同。两套 QLI 对象在同一布局各重复三次，输出摘要均一致。采用新回写的 256K 几何模拟，原始布局 24.81→30.26 ms，压缩布局 9.10→13.11 ms。保留原内核。精确平分时，在 253952/262144 键的两组 2048 行中，压缩页仅 2/0 行与原始索引集一致。只拆查询组或只将物理页视图切成 16 项且保留原逻辑位置，均 2048/2048 行一致。原模型差异的参考分数采集在独立备用 910C 上接续。[两臂和归因夹具](virtual-service/qli-token-merge/qli-token-merge-device-ties-and-layout.json)

DeepInfer 页归并在原 Ascend Triton 中将有效页的 bool 指针负载降成了 i8。显式比较后得到掩码，四组固定设备对照输出逐值一致、LSE 位级一致，严格同步保护通过。2048 行规则输入中额外峰值减少 20 MiB，耗时 30.50→283.31 ms，保留当前 packed 归并。另一个按同一查询的相邻 head 分块的候选已排入设备验证。[布尔修复和设备对照](deepinfer-packed-service/fused-page-merge/packed-fused-page-merge-boolean-device.json)

### 真实 256K QLI 截断边界与 DeepInfer head 分块

冻结冷 256K、C16 诊断中，rank 12 的 C1 第 141 行在缓存复用时交换一个索引，两臂均有 512 项，页表、候选块回映射和可见性核对通过。换入换出的参考分数差约 1.50×10⁻¹¹，即 0.26 个 FP32 ULP，一次 FP32 舍入均为 `0x3a03d341`。参考使用 FP16 中间操作数与宽累加，并记录了半精度次正规数。设备原始分数未返回，实际原生累加与次正规数处理未确认。服务保留逐值保护并退出，原 QLI 继续计分。[真实错位行回执](virtual-service/qli-token-merge/sglang-real-256k-cutoff-margin.json)

DeepInfer 用相邻八个 head 为一组后，四组 packed Prefill 设备测试输出与 LSE 均逐位一致，额外峰值各下降 20 MiB，同卡耗时分别从 10.04/9.83/30.35/39.16 ms 降至 8.56/8.51/28.64/34.03 ms。已准备同一备用 910C 的原 packed／head 分块冷 32K/C16 正式对照，采用相同模型、三层草稿配置与固定四提案。输入和编译状态须通过原资格校验，整模收益待结果。[分块设备回执](deepinfer-packed-service/fused-page-merge/packed-fused-head-tile-device.json)

首轮整模对照在租约前发现独立启动目录缺少已验证的整棵 packed 源码树和近期容器占用检查。已从原计分包复制并校验上述依赖，分别物化原归并与 head 分块源码。重建入口沿用原分块权重装载与设备双锁，并已创建原归并组运行目录。两组仍须各自通过冷态预热、输出和编译状态验收。[整模对照准备入口](deepinfer-packed-service/fused-page-merge/prepare_deepinfer_merge_model_pair.py)

### A3 原生 QLI 截断分数探针

独立诊断对象在 mode 2、显式宽度 576 的请求中保留前 512 个原索引，尾部 64 个整数槽记录分数名次 480–543 的 FP32 位型。标准 512 模式沿用原逻辑。三组同卡实验中，诊断宽度的前 512 项与同布局标准请求完全一致。短档和长档精确平分夹具分别有 32/2048 行原生等分，原始和压缩布局的分数区间逐位相同。普通 253952 键的 2048 行分数区间也逐位相同，原始布局的 512 项摘要与实测原对象回执一致。此次提供原生分数采集通道，真实 256K 复验在独立整机运行，原计分配置继续使用原设备包。[原生分数探针回执](virtual-service/qli-token-merge/score-probe/native-score-band-device.json)

### xLLM 共享 KV 冷 32K 正式回执

共享 KV、auto 索引及分页组合在冷 32K/C16 下正式完成 32/32，每条 1024 token。输入、零前缀、零新增编译和 116 个设备归属快照通过核对。独立 SQLite 窗口 3646.12 秒，输出 8.9871 token/s。客户端平均/P99 TTFT 318.660/787.229 秒，平均/P99 TPOT 1430.8/2771.5 ms/token。原候选在另一台 910C 的 8.9799 token/s 属跨机参考，两者尚不能分辨共享 KV 对整模的影响。该服务接续冷 64K 预热。[正式计分独立核对](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-formal32-qualified.json)

真实冷 256K/C16 的独立诊断在 rank 8 重现一行换入换出。加宽探针分别复现原始布局和压缩布局的标准前 512 项。两个布局的第 512 和 513 名原生分数全部为 `0x3a03d341`，因此这次真实差异可以定位为截断处平分时的选取行为。原严格逐值保护触发并结束诊断，保留原透出给模型的索引路径。[原生真机分数](virtual-service/qli-token-merge/score-probe/real-256k-native-cutoff-tie.json)

新的压缩页回退候选仍启用整模逐值比对。遇到平分、很小的边界分差、无效分数或候选不足哨兵时，整块回到原布局。CPU 七例通过，固定冷 256K/C16 的独立验证已启动，回退比例和是否还存在不同索引待测。[验证回退补丁](virtual-service/qli-token-merge/score-probe/qli-virtual-verified-cutoff-guard.patch)

### 256K 截断回退验证与 DeepInfer 同机 32K 基线

整分区回退在严格逐值验证的冻结冷 256K/C16 波次上完成 32 条各 1024 token。4224 次调用中 3073 次回到原布局，占 72.75%。有风险的查询行只占 0.16%。即使每个风险行都落在不同的四行组，选择性重算也只涉及至多约 0.64% 的查询行。新候选在两个真实设备夹具里保留原逻辑页位置，仅处理受影响的组。253952 键、2048 行的夹具重算 28 行，索引集匹配从 2043/2048 恢复到 2048/2048。已经启动新的整模严格逐值诊断，端到端性能仍待独立压测。[真实验证与选择性回退回执](virtual-service/qli-token-merge/score-probe/verified-cutoff-and-selected-fallback.json)

DeepInfer 两臂的原 packed 归并正式通过同一节点冷 32K/C16。32 条均为 1024 输出，零前缀且无编译活动。独立 SQLite 186.8828 秒、175.3398 token/s，客户端平均/P99 TTFT 23.001/48.429 秒，TPOT 65.7/136.5 ms/token。候选容器已核对只读挂载的 head 分块实现及实际开启的融合开关，正式成绩待收。[原组独立核对及候选容器指纹](deepinfer-packed-service/fused-page-merge/deepinfer-head-tiles-original-formal32.json)

按四行组回退的冷 256K/C16 逐值复验已完成，32 条输入和 1024 输出均与约定匹配。4224 次选用调用中无整分区回退，仅 55180/8650752 查询行重算，占 0.638%。原生 Top-K 校验未触发停机。单卡 2048 查询、253952 键下，原算子 24.02 ms，复用页表的有保护压缩方案 12.47 ms，计入页表准备为 24.79 ms。该条件下配方是否获益取决于页表实际复用，整模时间需要单独计分。[整模逐值验证](virtual-service/qli-token-merge/score-probe/real-256k-selected-group-exact.json) · [单卡耗时及正式预检](virtual-service/qli-token-merge/score-probe/selected-group-qli-cost-and-formal-preflight.json)

同一 910C 上的两臂冷 256K 正式对照已开始。两臂使用相同模型、运行包基底和四提案配置。原组使用原逻辑页；候选只开启已通过同负载逐值验证的压缩和选择性回退，计分阶段不再重复进行全量诊断比对。原组当前启动中，正式吞吐待收。

DeepInfer 的 8-head 臂正式段 32/32、零前缀和零新增编译，记录 176.131 token/s；第二次预热仍有 113 项编译产物变化，整轮排除。已从同宿主同镜像同候选复制 1991 个缓存文件，其中 241 个设备二进制，重跑保持同一模型、四提案及冷 32K/C16 冻结输入。[排除边界和重跑缓存](deepinfer-packed-service/fused-page-merge/head-tiles-qualified-formal-phase-warmup-rejected.json)

原 SGLang 服务的 Engram memfd 在三个 worker 里，两个大表的地址相对 2 MiB 均错开 704 KiB，worker 的 `ShmemPmdMapped` 为零，宿主的共享大页总量计数并非零。CPU 同一 16 MiB memfd 的两个映射中，2 MiB 对齐的别名全部以 PMD 映射，错开 64 KiB 的别名未以 PMD 映射。该证据区分了共享页背书与进程虚拟映射。候选仅提升虚拟地址对齐，大小仍按原布局。已在同节点安排当前正式对照后的隔离 UVA 测试，实际映射状态、输出及延迟待设备回执。[Engram 映射与隔离测试](engram-shmem-alignment/engram-shmem-cpu-alias-proof.json)

SGLang 首轮原组通过预热后，正式入口发现 52 份 worker 校验文件与本轮 16 个运行进程不一致。复用诊断资产时遗留了旧文件。两臂重建时排除旧输出和临时缓存目录，生成新的空校验目录，由本轮 worker 写入。新原组启动中，首轮未产生正式成绩。[计分重新启动的校验记录](virtual-service/qli-token-merge/score-probe/formal-pair-fresh-worker-evidence.json)

910C 隔离 UVA 探针用同一个 66 MiB 共享 Engram 表、两个虚拟别名测试 8192 个索引。对齐别名在 CANN 注册前后均保留 67584 KiB PMD 映射，错开 64 KiB 的别名为零，两者输出逐值相同。随机读两次对齐测量的组中位数为 0.2570 和 0.2825 ms，错开两组为 0.2716 和 0.2721 ms，局部连续读同样没有一致改善。该范围与真实约 96 GiB 表的访问不同，尚未验证整模收益。[Engram 设备同背书对照](engram-shmem-alignment/engram-shmem-alias-npu-proof.json)

### DeepInfer head 分块同机 32K 与 xLLM 冷 64K 预热

DeepInfer 候选用同宿主同候选缓存重跑后，两臂均通过预热与正式的冻结输入、C16、每请求 1024 输出、零编译和设备归属审计。独立客户端吞吐 175.3398→164.5279 token/s（−6.17%），平均 TTFT 23.001→20.498 s、平均 TPOT 65.7→72.5 ms。混跑区间 139.36→148.45 s，首 token 后均值 67.18→74.14 s；纯活跃 Decode 的驱动 rank 设备前向均值 58.09→56.86 ms。混跑前向记录均值 311.10→350.36 ms，尚不能把整轮差异归于单个算子。当前保留原 packed 归并。[同机正式与区间审计](deepinfer-packed-service/fused-page-merge/head-tiles-same-host-32k-qualified-comparison.json)

xLLM 共享 KV 冷 64K 首轮预热通过冻结 16 个输入、C16、全长、零前缀命中和零编译检查，SQLite 2721.13 秒。正式阶段已经开始，独立审计在原引擎身份和进程下等回执。SGLang 冷 256K 原组的重启门禁也通过了实际 QLI worker 证据校验，进入原组正式阶段。[xLLM 预热回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-warmup64-qualified.json)

SGLang 两臂的原组正式完成冷 256K/C16，32 条均为 1024 输出，输入与稳态资格通过。独立 SQLite 305.1655 秒、107.3778 token/s，客户端平均/P99 TTFT 55.266/117.435 秒、TPOT 89.5/179.5 ms/token。正式前核对本次 16 个 QLI worker，正式 12 次设备归属抽查无外部进程。选择性回退候选已启动，实际三项开关和源码指纹核验通过，正式成绩待收。[原组正式及候选身份](virtual-service/qli-token-merge/score-probe/original-formal256-qualified.json)

### xLLM 验证 Decode 的第二节点隔离采集

同一个冷 32K 引擎和运行包已在另一台 910C 校验。核对模型控制文件、142 分片、16 条冷 32K 输入、引擎和原生模块摘要，仍采用四提案及 DP4/EP16。固定 Quay 摘要的 ARM64/CANN 9.3.0 镜像已开始下载，采集控制器等待镜像与整机租约。线上四档计分继续独立执行。诊断请求保留每条 1024 token，原生 Ascend 采集在确认 16 个同批请求进入流式输出后打开；完成后分别导出 rank 0 和 rank 8，按各自的设备时钟统计活动并集，等待真实时间线。[便携采集预检](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/xllm-decode-profile-peer-preflight.json)

### SGLang 选择性四行组同机冷 256K 正式回执

两臂均通过冷 256K/C16 的正式资格，32 条各 1024 输出，冻结输入、两个阶段零编译和实际归属核对通过。独立 SQLite 确认原布局 107.3778 token/s，选择性回退 111.2062 token/s，单次配对提升 3.57%。平均/P99 TTFT 55.266/117.435→58.282/117.778 秒，TPOT 89.5/179.5→81.5/126.8 ms。正式墙时 305.1655→294.6598 秒，主要对应客户端混合区间 249.1544→239.0276 秒。此结果限同机冷 256K 一组配对，尚未达到阶段融合目标。[正式配对与独立时间线](virtual-service/qli-token-merge/score-probe/selected-group-same-host-formal256-pair.json)

同卡对 2048 行的五档合成逻辑键长度测量已完成，逐值均通过。32K/64K 在页表已准备时仍比原路径慢，128K 约需复用 12 次才覆盖一次准备成本。196608 与 253952 键在当前夹具中各需 2 次。保留现有 196608 门槛，这组微基准尚不足以改小上下文配置。[逻辑键长度和复用成本](virtual-service/qli-token-merge/score-probe/selected-group-logical-length-break-even.json)

### 独立采集的镜像与容器恢复

公开镜像有一层约 4.57 GB 持续重试。采集节点从已有同一镜像的节点接收归档并校验，Docker 导入后确认了原有 Linux ARM64 镜像配置摘要。首个采集容器在 OCI 阶段退出 125。启动器和上下文助手的目标文件不存在，运行时在只读任务目录下无法创建。入口现预置内容一致的目标文件，仍按原方式挂载。断网 CPU 容器通过两份文件的挂载和内容检查，修复后的原生采集容器已运行，设备时间线待导出。12 月 7 日合入的上游算子打包提交 `169c53edda45` 晚于该镜像构建。[恢复回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/xllm-decode-profile-image-mount-recovery.json) [采集入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/run_xllm_decode_profile_peer.sh)

### 关闭 FuseEP 路由工作区后的冷 256K 对照

两臂均关闭 FuseEP 路由工作区，候选启用选择性四行组回退。冷 256K 诊断通过 C16 下 32 条输入、每条 1024 输出和 4224 次保护调用检查。正式对照已启动，待收两臂独立客户端结果。该对照用来检验四行组回退能否与现有 Engram 配方叠加。[严格验证与计分预检](virtual-service/qli-token-merge/score-probe/workspace-off-qli-strict-and-formal-preflight.json) [运行入口](virtual-service/qli-token-merge/score-probe/run_sglang_qli_workspace_off_pair.sh)

xLLM 冷 256K 已预置条件续跑。原任务继续执行，只有正式阶段记录退出码 124 且命中原 10800 秒客户端时限时才触发。续跑等待已排队的同机参考组并沿用相同引擎和冻结负载，延长客户端时限至 28800 秒。[续跑条件](xllm-colocated-dp-budget/dp-prefill-deferral/long-phase-recovery/xllm-formal256-timeout-followup-preflight.json) [队列入口](xllm-colocated-dp-budget/dp-prefill-deferral/long-phase-recovery/queue_xllm_256k_after_timeout.sh)

### xLLM 上游昇腾算子包的兼容范围

核对上游 `169c53edda45`。QLI V3 Python 入口在 CPU 接口检查中完整转发原生 schema 的 18 个参数，覆盖产出和消费候选块两种模式。这个提交在算子包里注册了入口，框架源码中尚未找到 QLI V3 调用点。V4.1 选项校验仍禁用四提案，现有 ACL 前置补丁在该提交的三个文件上无法直接应用。[源码与接口回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/xllm-a3-package-composition.json) [CPU 接口检查](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/check_qli_v3_candidate_lengths.py)

在原 `2437a395e284` 上只合入新算子包、必要的构建前置、供应商注册，再叠加已有 ACL 前置和分组索引复用补丁。独立 Git 索引成功生成候选源树 `e43ca786988a`。后续需要用固定 A3/CANN 9.3.0 构建并验证 C1/C2 图重放，当前未测设备算子和端到端性能。[源树合成入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/compose_ascend_package_for_acl.sh)

### 路由工作区关闭后的四行组正式对照

冷 256K/C16 同机两臂均通过固定输入、预热和正式无编译检查。32 条正式请求各输出 1024 token。独立 SQLite 复算确认吞吐从 101.6463 提升至 107.6419 token/s，增加 5.90%。平均/P99 TTFT 为 57.828/118.212→59.207/117.534 秒，平均/P99 TPOT 为 98.0/225.5→86.3/183.4 ms/token。墙时缩短 17.96 秒，客户端混跑区间缩短 24.21 秒，纯流式区间增加 6.15 秒。该配对确认关闭路由工作区时四行组仍有收益，当前最高观察值仍为先前的 111.4364 token/s。[正式对照回执](virtual-service/qli-token-merge/score-probe/workspace-off-qli-formal256-pair.json) [离线复算入口](virtual-service/qli-token-merge/score-probe/audit_qli_formal_arm.py)

### xLLM Decode 原生设备采集与 QLI V3 编译

16 条冷 32K 请求都已进入流式输出后开启原生采集。期间 rank 0 投机执行计数增加 25，开始和结束接口均返回 200。首次导出的子进程不能创建线程。使用固定镜像从原始副本重新导出后，rank 0、8 独立设备时钟跨度均约 12.4 秒，通信活动区间并集分别为 5.375 秒、4.089 秒。两路各有 25 次候选块掩码扩展，`[5,4098]` 扩至 `[5,32784]`，活动并集分别为 567.3、561.0 ms。通信和其他设备工作可能重叠。这组诊断用于选择后续掩码改写和通信等待实验。[设备回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/xllm-cold32k-native-decode-device-window.json) [原始采集重导出](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/reexport_xllm_ascend_capture.sh)

组合源码的 QLI V3 AscendC 两个变体已在固定 ARM64/CANN 9.3.0 镜像中编译。OP API 与 AiCPU 库已生成，ELF 可见 QLI V3 启动和工作区查询两个符号。当前验证到编译及链接，设备算子输出和图重放仍待实机检查。[编译回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/xllm-upstream-qli-v3-native-build.json) [编译入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/build_xllm_upstream_qli_v3.sh)

### xLLM 候选块掩码展开实测

在固定镜像的 910C 单逻辑卡上，广播展开、预计算列索引和原 `repeat_interleave` 在三组形状逐值相同。ACLGraph 捕获后更换输入及全空行也通过。实际出现的 `[5,4098]→[5,32784]` 形状的图重放设备耗时中位数为 22.6492→0.0327 ms，尾块和 20 行的结果同向。已在隔离运行包替换两处扩展，重新生成校验清单，旧运行包逐文件校验仍通过。相同冷 32K/C16 和四提案的整模诊断容器已运行，设备窗口和端到端收益待收。[单卡和整模预检](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/candidate-mask-expansion-910c-and-live-preflight.json) [探针](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/probe_xllm_candidate_mask_expansion.py) [运行包补丁入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/stage_xllm_mask_broadcast.py)

xLLM 原冷 256K 正式在 9384.115 秒时遇到 43200 秒整轮时限，早于 10800 秒单阶段时限。主控日志和阶段边界证实了退出原因。已修复主控超时回执并安排同机条件重跑，沿用原引擎和冻结负载，待现有参考组结束后开始。[超时与续跑回执](xllm-colocated-dp-budget/dp-prefill-deferral/long-phase-recovery/xllm-formal256-campaign-timeout-recovery.json)

### xLLM QLI V3 单卡资格与掩码整模诊断

QLI V3 补齐 CANN 注册、AiCPU、OP API 与 Torch 绑定后，构建机仍未通过 HAL 枚举。同一包经摘要校验转到已经验证设备访问的 910C。C1/C2 均完成 5 行、4 槽的 eager 和 ACLGraph 重放。在 1024 键验证精确索引集合，扩至 32784 键后验证因果索引、唯一性、数量和精确 TopK 分数。多个 FP16 分数相同时允许等分键。四组均覆盖空槽和长度变化，设备门禁退出 0，待验证模型调用。[设备回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/xllm-upstream-qli-v3-same-image-device-qualified.json) [运行包构建](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/assemble_xllm_qli_v3_probe_package.sh) [设备入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/run_xllm_qli_v3_probe.sh)

同机冷 32K 整模诊断中，两路设备时间线各 25 个展开记录都降为 0。两路非通信活动区间各少 579.0 和 552.4 ms，通信区间变化方向不同。通信主要来自 AllGather 和 AllReduce。已启动该改动的同机正式配对，使用相同原始请求、模型、四提案和 AISBench 入口，待收正式结果。[整模设备对照](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/xllm-broadcast-mask-model-decode-comparison.json) [正式配对入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/run_xllm_mask_formal_pair.sh)

### xLLM 主机上的 vLLM 四提案参考

同一主机的 vLLM 四档通过独立 SQLite、冻结输入及稳态检查。32K、64K、128K、256K 输出吞吐分别为 369.9151、225.0175、127.7705、72.8107 token/s。当前 xLLM 已验收的前三档均低于这组参考，256K 待续测。256K 首次续测因私有 runner 未传入任务根在客户端预检退出，已显式传入任务根并重新启动同配方。[四档参考及延迟](vllm-same-host-reference/xllm-host-vllm-four-proposal-4tier-qualified.json)

xLLM 共享 KV/auto 的另一台 910C 冷 64K 正式通过独立检查。32 条请求各输出 1024 token，零编译，吞吐为 4.7745 token/s。客户端平均/P99 TTFT 为 630.649/1861.413 秒，平均/P99 TPOT 为 2698.6/5186.4 ms/token；混合等待和流式输出覆盖批次墙时约 79.78%。两台主机的结果暂缺配对控制。[共享 KV 冷 64K 回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-formal64-qualified.json)

### xLLM QLI V3 模型调用与通信计数

在已验证的广播掩码源码上加入显式 V3 路径。候选生产端把设备计数传给消费端，消费端在同一候选池内复用稀疏元数据。CPU 调用对照核实 C1/C2、V2/V3、候选池更新、五行输出索引与填充。以单卡已验的相同供应包重建隔离运行环境，清单和启动入口复现相同。固定冷 32K/C16 四提案的模型诊断等同机掩码配对释放设备后开始。验收入口要求 16 个 rank 均有原生提交和 V4.1 图重放记录，并核对两个压缩比例和生产消费模式。[源码与排队回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/xllm-qli-v3-model-dispatch-and-queued-profile.json) [运行包生成入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/prepare_xllm_qli_v3_profile_runtime.py)

使用 CANN 通信汇总复核上一组掩码配对。四份设备记录各显示 245 次 AllGather 和 430 次 AllReduce，调用数相同而时长不同。后续需要把通信活动与各 rank 的输入就绪和同步边界对应，确定可减少的等待。[CANN 汇总回执](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/xllm-mask-cann-collective-counts.json)

### xLLM AllGather 的提交前时间

用同一广播掩码采集重导出 rank 0、1 和 4 的 CANN 数据库。按通信组、原始操作标识、参与设备数和元素数配对。rank 0/4 共享四卡组的 215 次 AllGather 中，rank 4 每次都先开始，两路开始时间差的中位数为 20.456 ms，结束差为 0.018 ms。rank 4 在 rank 0 开始前的累计通信区间为 5.236 秒，其中 4.919 秒在 rank 0 关联的 `launch` 节点进入之前。该段有 3.616 秒被 ACL API 调用覆盖，观察到的主要调用包括 kernel launch、ReduceSum 及工作区查询。后续用同一统计边界核对 V3 是否缩短提交前时间。当前证据覆盖关联的 CANN 节点，没有定位具体 Python 调用点。[跨 rank 对照及原件摘要](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/xllm-cold32k-collective-launch-attribution.json) [启动节点分析](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/analyze_xllm_collective_enqueue.py)

冷 32K 掩码原组首轮预热 16 条满长、零前缀命中，新增了 12 个编译文件。该轮不计入正式配对，保留原始段，并准备带预热重试的客户端。资格复测等已排队的 V3 诊断终止后执行，沿用固定输入、同一宿主和原候选开关。[预热资格与恢复](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/xllm-decode-profile-peer/xllm-mask-cold32k-warmup-compile-recovery.json)

### DeepInfer packed Prefill 分块与页表

DeepInfer 将每条查询展开到五个选中页。备用镜像的 910C 单卡筛选中，广播展开与原查询逐值一致，完整 64 行连续 BF16 输入的中位耗时由 0.0373 增至 0.0701 ms，保留原查询复制。[查询展开实测](deepinfer-packed-service/packed-prefill-geometry/deepinfer-packed-query-copy-screening.json)

在原正式镜像与原生算子包中，复用静态页表并将分块增至 128 行，使 515 行和 2048 行 packed Prefill 分别从 11.97 降至 10.26 ms、43.71 降至 36.57 ms，输出及 LSE 逐值一致。2048 行 TorchNPU 额外峰值增加约 121 MiB。256 行在该形状下降至 35.67 ms，相对 128 行多用约 253 MiB。选择 128 行进行冷 64K/C16 同机整模配对，独立核验已排队。函数级结果尚未换算为正式吞吐。[分块实测](deepinfer-packed-service/packed-prefill-geometry/deepinfer-packed-query-geometry-device-qualification.json) [配对入口](deepinfer-packed-service/packed-prefill-geometry/run_deepinfer_packed_geometry_pair.sh)

用已验 DeepInfer 客户端流式记录与同机四提案 vLLM 比较。保持每条请求首 token 后的时长时，64K、128K、256K 的 C16 批次耗时下界仍比参照多 89.31、249.63、351.47 秒。该计算把首 token 当作立即可用，用于检验是否必须缩短观察到的首 token 后区间。此区间含 Prefill 和 Decode 的交错影响。[对照耗时下界](deepinfer-packed-service/packed-prefill-geometry/deepinfer-mixed-headroom.json)

### SGLang 昇腾 Engram 融合门控

已计分的昇腾 Engram 层在门控使用逐算子路径，实测 `aten::copysign.out` 回退到 CPU。沿用 SGLang 原有 FP32 融合归约，并参考 xLLM 的昇腾启动方式，为 4 路、5120 隐藏维加入原生 Triton 门控。固定镜像单卡上，5 行为 0.6400→0.1263 ms，8192 行为 12.1778→2.8316 ms。BF16 最大绝对差 0.00390625，图像屏蔽行保持逐值一致。5、20、512 行各完成四次更换输入与屏蔽掩码的 ACLGraph 重放。[原件与时延](sglang-engram-a3-gate/sglang-a3-engram-gate-device-and-model-preflight.json) [运行源码生成](sglang-engram-a3-gate/prepare_sglang_a3_engram_gate.py)

冷 256K/C16 同机正式配对和独立审计均已排队。两臂保留同一套选择性四行组和关闭路由工作区的配方，唯一启动差是 `SGLANG_NPU_FUSED_ENGRAM_GATE`。等待整机和生成回执，设备级结果尚未换算为 TPS。[整模配对入口](sglang-engram-a3-gate/prepare_sglang_a3_engram_gate_pair.py) [实际挂载检查](sglang-engram-a3-gate/audit_sglang_a3_engram_pair_live.py)

### xLLM 冷态输入与流式输出的调度

冷 64K 共享 KV 的混跑区间为 5475.68 秒，只有 508 个 SSE 时间戳；仅流式区间为 1077.63 秒，记录 8964 个。最长无任何新帧的间隔为 249.05 秒，开始时有 4 条已流式和 12 条待首 token。冷 32K 掩码原组的正式段独立复算为 9.4346 token/s，32 条满长、零前缀和零编译。该段最长无新帧 162.27 秒，当时 14 条已流式和 2 条待首 token。首轮预热有编译，32K 整对排除。[64K 时间线](xllm-colocated-dp-budget/decode-after-prefill/xllm-cold64-streaming-and-scheduler-qualification.json) [32K 正式段诊断](xllm-colocated-dp-budget/decode-after-prefill/xllm-cold32-compile-affected-pair-diagnostic.json)

4 提案的独占路径默认 Prefill 优先。候选在上一轮是 Prefill 且两种队列均有活跃请求的场合，提供一次独立的 Decode 步，之后沿用原 Prefill 优先级。保留恢复等待器和无可调度 Decode 时的已有路径。CPU 夹具验证了开关、轮转、无资源和恢复；ARM64 重链先复现原计分二进制，再只替换调度策略对象。冷 64K 两臂使用同一个新二进制，仅切换调度开关，待原 256K 结束后开始。独立审计核对原始 SSE 时间、TPS 及选项中的吞吐权衡。[源码补丁](xllm-colocated-dp-budget/decode-after-prefill/prefill-first-decode-opportunity.patch) [CPU 夹具入口](xllm-colocated-dp-budget/decode-after-prefill/run_xllm_decode_after_prefill_cpu_check.py) [同机配对入口](xllm-colocated-dp-budget/decode-after-prefill/run_xllm_decode_after_prefill_pair.sh)

### xLLM 原生 QLI V3 整模设备验证

冷 32K/C16 的四提案诊断采集成功。16 个服务 rank 均提交 C1 的模式 1 和 2、C2 的模式 3，并观测到 5 行和 20 行 ACLGraph 重放。采集期间 16 条请求持续 Decode，新增前缀命中为零。rank 0 和 rank 4 的 CANN DB 分别记录 64 次 `XllmKernelQuantLightningIndexerV3Va` 设备任务和 64 次对应 ACLNN 下发，原广播掩码诊断的两个 DB 均无 V3 任务。[16 rank 见证](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/xllm-qli-v3-cold32-live-capture.json) [设备复算](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/xllm-qli-v3-model-device-task-witness.json)

固定这两张设备的四卡 AllGather，基线和 V3 窗口各配对 215 和 344 次。启动差中位为 20.46 和 8.51 ms，P95 为 44.18 和 20.17 ms。两个窗口的工作量有别，差异用于决定正式复验。冷 32K 的 V2/V3 两臂复用同一执行文件、注意力源码、INT8 数据布局、图与四提案设置，并关闭 profiling。两臂切换原生供应包和 V3 分支，正式回执另从客户端 SQLite 核对。[正式配对入口](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/upstream-ascend-package/run_xllm_qli_formal_pair.sh)

### DeepInfer W8A8 共享专家与路由通信重叠

Foundry 历史领先的 32K/C8 数据来自约 90% KV 命中、TP8×DP2 的服务。该历史配方的共享专家多流单项由 568.48 提升至 583.97 token/s。当前 PR #285 W8A8 在路由合并后串行计算共享专家。本候选提前在侧流执行共享上投影和 SwiGLU，末端仍按原方式累加到路由输出。Prefill 保留原执行路径。[历史原件](https://github.com/wio1997/Inference-Foundry/blob/ea3b18d3222259902d9c31957e635724f5ef5d3e/projects/deepinfer-dsv41-910c/optimizations/20261028-device-hash-overlap/RESULTS.md)

在固定 910C 和 CANN 9.2.1 镜像，模型形状的 5、20、64 行均通过严格捕获、变化输入和四次图重放，输出逐值一致。无通信时图时延增加约 4%–8%。加入两段真实 HCCL AllToAll 时，两 rank 图时延均减少约 17%–21%。路由投影仍使用合成矩阵，设备结果用于选择冷 64K/C16 的 EP16 单机 A/B。正式两臂复用同一 packed 预填充、图、四提案和模型文件，仅切换侧流。独立 SQLite 审计已排队。[设备原件](deepinfer-shared-expert-overlap/deepinfer-shared-overlap-device-screening.json) [源码生成器](deepinfer-shared-expert-overlap/prepare_deepinfer_shared_overlap.py) [整模配对入口](deepinfer-shared-expert-overlap/run_deepinfer_shared_overlap_pair.sh)

### xLLM 纯 Decode 的 ACLGraph 执行归属

冷 32K 的 V2 广播掩码与 QLI V3 诊断原件均为 16 条持续流式 Decode。重读这两次采集的 rank 0/4 CANN DB，四份均无 `MODEL_EXECUTE` 表，设备 `TASK.modelId` 均为未归属值。rank 0 的两个窗口分别记录 235,920 和 435,392 次 `aclrtLaunchKernelWithHostArgs`。两次窗口的工作量有别，这些记录需要绑定到模型实际执行路径。单卡 eager/图对照止于 CANN 9.3.0 的设备枚举，采集标记的解释仍待验证。[原件摘要](xllm-aclgraph-capture-attribution/xllm-acl-route-profile-preflight.json)

给实际 QLI V3 target executor 加入可选的诊断计数，记录每轮目标图重放、图未准入回退和无图 runner 回退，以及本地行数和 PAD 后图大小。采集器仍用固定冷 32K/C16 和四提案，在 16 rank 分别按 profiler 开关时间取样。生成的实际源码通过 CPU 路由和时间窗夹具，真机诊断已排队。[诊断入口](xllm-aclgraph-capture-attribution/run_xllm_acl_route_profile.sh) [原始日志验算](xllm-aclgraph-capture-attribution/summarize_xllm_acl_routes.py)

### xLLM 冷档复测与 SGLang Engram 备用节点

冷 32K 掩码复测的原组通过预热和正式，独立 SQLite 复算为 8.7534 token/s，平均 TTFT 311.725 秒、平均 TPOT 1460.9 ms，正式 32/32 满长。掩码候选仍在预热。冷 256K 同容器复试预热 16/16、零前缀和零编译，独立计时 6214.05 秒，已出现正式请求阶段。[独立回执](xllm-cold32-original-and-cold256-retry-audited.json)

共享 KV + auto 的冷 128K/C16 正式独立复算为 3.1938 token/s，32 条均满长，零前缀、零编译。混跑 8698.21 秒共观测到 418 个 SSE 帧时间戳，仅流式 1028.19 秒有 8982 个。最长无新帧 549.09 秒，起点为 14 条流式、2 条待首 token。该诊断继续指向混跑下发与流式输出的相互影响。[128K 资格与流式时间线](xllm-colocated-dp-budget/dp-prefill-deferral/grouped-qli-measured-acl/prefill-diagnostic/shared-kv-auto-formal128-qualified.json)

SGLang 冷 256K Engram 对照在原节点整机等待退出 73，两臂均未启动。备用节点校验了原镜像和 AISBench 镜像、模型六项控制和 142 个分片、冻结预热与正式输入。两臂 28 个挂载文件的 SHA 一致，归一化启动参数仅有 Engram 门控差。已接续整机等待并启用独立审计。[迁移验证](sglang-engram-a3-gate/sglang-engram-gate-spare-recovery.json) [迁移入口](sglang-engram-a3-gate/relocate_sglang_a3_engram_gate_pair.py)

### SGLang 冷 256K FuseEP 设备分项

按原始 CSV 一对一复核第 1、32 个 8192-token Prefill chunk。不同 TP 首 rank 的 40 次 FuseEP 均为本地 2048 行，同一形状下后段 40 个调用时延均更高。中位时延 2.425→3.803 ms，矩阵乘累加计数器中位 0.425→1.035 ms，等待计数器中位 0.205→0.190 ms。后段样本的计算活动增大，实际 expert 接收行和跨 rank 共用资源仍需区分。现有精确容量每层需要全量专家直方图，已准备直接按 16 个 owner 计数的夹具，备用单卡试跑未越过设备枚举，正式路径继续使用原容量实现。[双窗设备原件](sglang-fuseep-prefill-owner-count/sglang-fuseep-prefill-counters.json)

### xLLM 1017 W8A8 融合专家通信恢复

较早计分的 PR #2844 在 V4.1 构造中显式接入融合 MC2，先按 attention TP 切分实际 token，再用原生融合算子派发并汇总。本轮回读 CANN 9.3.0 的实际模型文件，确认 W8A8 现走 DP 激活汇集、本地专家计算和 EP 归约，长 Prefill 还会分成 1024 行的 DP 窗口。运行版本的差别给出了可验证的优化方向。设备构建绑定原模型的 384 专家、top-6、5120 隐藏维和 SwiGLU clamp10。

已定点编译 xLLM AscendC 的 DispatchFFNCombine，ARM64 Torch 桥加载并解析了两个 ACLNN 符号。用实际 `TokenParallelLayout` 的 16 rank CPU 夹具验证不等宽、空 rank、整批 padding、输出顺序和缩放编码。备用机 ND、NZ 两组在 ACL 507899 初始化失败，未到算子。已把相同包和桥迁到已验证设备入口的 910C，排在同机诊断之后验证四 rank 5/20 行、路由计数、clamp 与 ACLGraph 重放。[构建与验证回执](xllm-w8a8-fused-ep/xllm-w8a8-fused-ep-preflight.json) [设备验证入口](xllm-w8a8-fused-ep/run_xllm_fused_ep_probe.sh)

按实际 `DeepseekV4MoE` 源码接入可开关的 eager Prefill 派发。路由函数、共享专家和 attention TP 输出顺序沿用原实现，候选按全局 DP 计数确定参与条件和分块，并保留原图和纯 Decode 路径。固定镜像的 CPU 预检覆盖原路由、各 rank 一致性和 64 个容量对照。QLI V3 与融合 MoE 的 45 个共有文件逐字节一致，在原运行包中给 MoE 补入 7 个设备文件并合并设备索引，宿主库保持相同。在独立 910C 的 ND 图与计数验证通过后，已排队的同机冷 32K/C16 诊断将核对 16 个 rank 的真实 Prefill 调用。[模型接入回执](xllm-w8a8-fused-ep/xllm-w8a8-fused-ep-prefill-model-preflight.json) [模型诊断入口](xllm-w8a8-fused-ep/run_xllm_fused_ep_prefill_model.sh)

在同一融合供应包上增加可独立切换的 DSA Decode 图路径。每个请求图的设备掩码在采集前分配，按真实 DP 行数原位刷新。CPU 用实际重放准备函数验证了 20→5→0→15→20 行、有效位置 0 和缺失扁平 slot 的情形，TP 切分后只有有效行进入派发。候选按设备掩码决定有效行，图桶容量保持固定。整模诊断等待 Prefill 候选真实通过后验证 16 个 rank 的图内调用。[Decode 接入回执](xllm-w8a8-fused-ep/xllm-w8a8-fused-ep-decode-model-preflight.json) [诊断入口](xllm-w8a8-fused-ep/run_xllm_fused_ep_decode_model.sh)

### xLLM 冷 32K 掩码正式配对与官方模型草案

同机冷 32K/C16 的两臂都在重复预热后通过稳态，正式共 64 条均满长且零前缀命中。独立 SQLite 复算广播掩码由 8.7534 提升至 10.3429 token/s，平均 TTFT 311.725→259.478 秒、平均 TPOT 1460.9→1272.6 ms。运行清单只变一份 attention 源，16 rank 启动参数一致。最长有活跃流但无新 SSE 帧的间隔 162.04→102.02 秒；混跑少 549.66 秒，纯流式多 32.84 秒。按相同输入配对，完整渲染文本有 1/32 相同，固定答案质量仍待核对。[同机原始证据](xllm-cold32-verified-mask-pair.json)

官方 #2960 已并入主线，当前已构建 QLI 的尾块修复源与官方修订逐字节一致。Quay 最新 A3 标签仍指向本轮固定镜像。上游草案 #3011 的 W8A8 目标使用 CANN MegaMoE，草稿使用 DispatchFFNCombine。作者报告的热前缀 C32 W8A8 平均 TPOT 为 xLLM 12.44、vLLM-Ascend v0.34.0rc1 12.36 ms/token。该组使用不同主机和五提案。已固定草案 SHA，核对 12 个子模块 pin 与当前镜像源码相同，完成 SDK-free wheel 构建，真实 A3 原生构建和本项目冷态口径仍待验证。[本地预检](xllm-upstream-pr3011-preflight.json) · [官方草案](https://github.com/xLLM-AI/xllm/pull/3011) · [官方算子打包](https://github.com/xLLM-AI/xllm/pull/2960)

### SGLang A3 有界回放冷 256K 结果

同一 910C 上，冷 256K、C16、四提案、32 条正式请求各输出 1024 token。融合候选正式吞吐 135.1488 token/s，比此前同机 105.4439 高 28.17%。平均及 P99 TTFT 分别为 42.1401、82.7036 秒，平均及 P99 TPOT 为 69.0、140.3 ms/token。16 条预热与全部正式请求匹配冻结数据，两阶段均未见编译活动。固定答案 16/16，短正控 2/2。预热与正式均从留存的 SQLite 时间点独立复算，正式批次用时 242.459 秒。 [正式回执](sglang-a3-bounded-replay/a3-tail-cold256-formal-qualified.json) · [同机历史基线](sglang-a3-mega-moe/cold256-common-original-qualified.json)

相对于该同机基线的 1.5 倍，当前还差约 23.02 token/s。候选使用前 20 层全跨度 Prefill，尾段回放 128 行。该成绩来自一次运行，可重复性待验证。 [运行入口](sglang-a3-bounded-replay/run_sglang_a3_tail_formal.sh) · [宽行口径](sglang-a3-bounded-replay/a3-tail-formal-bounded-readiness.json)

### SGLang A3 有界回放冷 128K 结果

同一候选在冷 128K、C16、四提案下正式达到 221.4634 token/s，32 条请求各输出 1024 token。均值及 P99 TTFT 为 19.8960、39.5672 秒，TPOT 为 48.9、101.8 ms/token。两阶段检查均满足冻结输入、冷前缀和零编译。固定答案 16/16，短正控 2/2。此前 128K 暂定参考 164.6111 token/s 的 1.5 倍为 246.9167 token/s，现差 25.45 token/s。最终分母仍需按同机要求冻结。 [128K 回执](sglang-a3-bounded-replay/a3-tail-cold128-formal-qualified.json) · [历史参考](single-node-contract.md)

运行入口最后可传入多个冻结档位。入口按计分程序要求从短到长排序，每档依次清除请求缓存、预热和计分，随后逐档检查固定答案。32K 与 64K 共用启动后的运行环境。 [多档运行入口](sglang-a3-bounded-replay/run_sglang_a3_tail_formal.sh)

### 有界回放单机四档复核

同一台 910C、同一候选先后从三个独立服务进程完成四档。每档 C16、四提案、16 条冷预热和 32 条正式，计分输出固定 1024 token。独立 SQLite 复核覆盖全部 192 条请求，预热和正式均检查冻结输入、缓存清理和编译活动。每档固定答案 16/16、短正控 2/2。 [四档归并](sglang-a3-bounded-replay/a3-tail-four-tier-qualified.json) · [32K、64K 正式回执](sglang-a3-bounded-replay/a3-tail-cold32-cold64-formal-qualified.json)

| 输入 | 输出 token/s | TTFT 平均/P99（秒） | TPOT 平均/P99（ms/token） |
| ---: | ---: | ---: | ---: |
| 32K | 442.4977 | 5.0653 / 12.6641 | 25.2 / 43.9 |
| 64K | 361.2693 | 9.5570 / 19.7341 | 29.5 / 50.8 |
| 128K | 221.4634 | 19.8960 / 39.5672 | 48.9 / 101.8 |
| 256K | 135.1488 | 42.1401 / 82.7036 | 69.0 / 140.3 |

对应同机四提案 vLLM 的吞吐为 320.57、238.77、132.27、75.24 token/s，融合版分别达到 1.38、1.51、1.67、1.80 倍。同口径最佳单框架成绩仍待冻结。 [四提案 vLLM 回执](vllm-same-host-reference/spec4-deepinfer-host-qualified-prefix.json)

32K 和 64K 的路由原件中，分别有 3 次和 2 次请求已发给当时满载的 DP 组，且其他组有新鲜快照显示可用槽位。新候选保留轮转，允许每轮一次向已经参加过该轮的空闲组补位。两档同机对照已接续，端到端结果待测。 [控制证据和候选](sglang-a3-bounded-replay/a3-short-refill-spare-preflight.json) · [候选生成](sglang-a3-bounded-replay/prepare_refill_spare.py)

跨轮补位的同机对照完成。32K 正式实际跨轮一次，吞吐从 442.4977 提至 468.7332 token/s（+5.93%），P99 TTFT 从 12.6641 增至 16.7361 秒。64K 正式没有跨轮，吞吐从 361.2693 降至 355.2510 token/s（−1.67%），控制配方继续作为 64K 的结果。两档均通过独立计时复核和固定答案。32K 的吞吐提高伴随首字时延变化，保留为单次独立候选。 [短档同机回执](sglang-a3-bounded-replay/a3-short-refill-spare-qualified.json)

冻结 32K 补位候选后，单独替换为此前核验过的 FuseEP split 5 包。实际当前算子对象与该包的三份对象摘要均有差异。候选已接续，计分前核对实际容器的库映射和三份设备对象。 [组合预检](sglang-a3-bounded-replay/a3-short-split5-preflight.json) · [同机接续入口](sglang-a3-bounded-replay/run_split5_after_xllm.sh)

split 5 对照实际在 16 个进程读回库映射及 3 个设备对象。冷 32K 为 415.7698 token/s，对补位候选 468.7332 下降 11.30%。平均/P99 TTFT 为 4.8327/9.9550 秒，TPOT 为 30.1/53.1 ms/token。32 条正式满长、固定答案 16/16。该组合保留作首字延迟取舍证据，当前最高吞吐沿用上一个补位候选。 [正式回执](sglang-a3-bounded-replay/a3-short-split5-qualified.json)
