# 910C 双机 1P1D 调整记录

时间为北京时间 2026-11-29。P 和 D 分别表示 Prefill 与 Decode 宿主。当前记录覆盖资产准备和 vLLM 启动。

| 时间 | 调整与原因 | 机制 | 结果与证据 |
| --- | --- | --- | --- |
| 08:33–08:38 | 从单机切到双机，解决 8+8 逻辑设备拆分的 HBM 不足 | 权重头部显示主模型 routed expert 的三个 INT8 权重组共 506.25 GiB，八个逻辑设备的现场可用 HBM 低于这一数值。P、D 各获得完整 16 逻辑设备 | 两台设备健康。六份权重控制文件与历史匹配，每台 142 分片共 781,343,665,008 字节。[资源与版本](../../reproduction/20261129/1p1d/evidence/preflight.json) |
| 08:45 | 两机认领资源后启动 vLLM 的 FlashComm1 候选 | P 用 DP4×TP4，D 用 DP8×TP2。由 MooncakeHybridConnector 跨角色传 KV。P eager，D 配置解码图 | 08:51 P 的 4/4 API 就绪。P rank 0 的目标权重加载用时 48.13 秒，DP0 的 KV 容量为 1,743,106 token。D 继续冷盘加载。[启动入口](../../reproduction/20261129/1p1d/README.md) |
| 08:46–08:50 | 用两机点对点传输恢复镜像和源码准备 | D 侧 Docker 守护进程解析镜像仓库失败。由 P 导出已有固定镜像，由 D 传回已校验的固定源码归档 | 两机镜像 ID 与历史一致，八份负载由相同归档还原并校验。[资产核对](../../reproduction/20261129/1p1d/evidence/preflight.json) |
| 08:50–08:52 | 源码 CPU 构建缺少 `patchelf`，改用匹配的历史算子工件 | 逐个核对 QLI、FuseEP、登记库和接入扩展 SHA-256，再复用对应目录与扩展 | 两机各有 23 个二进制 SHA 与归档匹配，包括 8 个关键算子文件。两套 SGLang 角色命令的挂载均存在。[安装核验入口](../../reproduction/20261129/1p1d/stage_verified_binaries.py) |
| 08:54–09:05 | P 缓存清理接口返回 HTTP 404，启用 `VLLM_SERVER_DEV_MODE=1` 后重新启动 P | 恢复阶段前缀缓存清理入口。保留 D 的同一容器和权重读入进度 | P 第二代重新取得既有设备锁，4/4 API 就绪，4/4 缓存清理调用返回 200。[当前现场摘要](../../reproduction/20261129/1p1d/evidence/preflight.json) |
| 09:18–09:19 | 等待所有角色 API 就绪后启动代理并做真实生成 | 代理将 Prefill 生成的 KV 交接参数传给 Decode，后者通过 Mooncake 搬运 KV | 代理返回 3 个生成 token，Decode 两个 TP worker 记录同一请求 KV 搬运完成。首请求仍有 Triton 准备活动。[现场摘要](../../reproduction/20261129/1p1d/evidence/preflight.json) |
| 09:20–09:24 | 先完成 32K 预热，再经两机快照确认正式窗口的设备归属和编译状态 | 清理前缀缓存后复用固定 C16 和 1024 输出，保留逐请求时钟。以 formal 前后两个角色的缓存和编译日志核对是否存在编译 | 32/32 正式请求，输出吞吐 631.0994 tok/s。两机无观测到的编译活动，Decode 对 32 条请求记录了 64 个 KV 搬运事件。[32K 证据](../../reproduction/20261129/1p1d/evidence/vllm-32k.json) |
| 09:27–09:45 | 排除 64K、128K、256K 首轮正式窗口，使用现役缓存重测 | 将每个新编译文件的 mtime 对齐 AISBench CLI 边界。保留失败门槛的全部原件和检查记录 | 三档分别有 24、8、8 个 Prefill 缓存文件在正式窗口内写入，均已排除。64K 涉及 indexer 准备，128K/256K 涉及 DFlash 输入准备。[初轮证据](../../reproduction/20261129/1p1d/evidence/vllm-compile-affected.json) |
| 09:46–09:49 | 用原有进程和已生成缓存复测 64K | 保持模型、并行、请求和前缀缓存清理策略。正式结束后先记录两机设备和编译证据，再放行后续预热 | 64K 32/32，391.3536 tok/s。计分前后两机均无观测到的编译活动。[64K 证据](../../reproduction/20261129/1p1d/evidence/vllm-64k.json) |
| 09:49–09:55 | 用现役缓存复测 128K | 延续同一对服务和相同负载口径，在计分前后核对两角色 | 128K 32/32，206.9611 tok/s。两节点缓存和编译日志均通过门槛。[128K 证据](../../reproduction/20261129/1p1d/evidence/vllm-128k.json) |
| 09:55–10:05 | 用现役缓存复测 256K | 延续同一对服务，保留 16 条预热、32 条正式及两机前后快照 | 256K 32/32，96.9965 tok/s。两节点缓存和编译日志均通过门槛。[256K 证据](../../reproduction/20261129/1p1d/evidence/vllm-256k.json) |
| 10:05–10:08 | 换配 SGLang，复用单机 QLI、FuseEP 与四提案配置 | 关闭本任务 vLLM 角色，核对退出后重新持有两机设备锁，以独立 P/D 模式启动 | 两角色均识别全部 16 个逻辑设备。DeepSeek-V4.1 DSpark PD 参数校验拒绝 `ascend` 后端。[排障证据](../../reproduction/20261129/1p1d/evidence/sglang-transport-bringup.json) |
| 10:09–10:14 | 切到固定代码允许的 Mooncake，补齐镜像依赖 | 从固定 vLLM 镜像提取 Mooncake 0.3.13 及打包库，核对 NPU transfer 模块在 SGLang 镜像内加载，保留静态 DSpark 校验 | 两节点 CPU ABI 通过。实际模型启动时，Mooncake 解析原地址时告警，随后 `aclrtGetCurrentContext` 失败。[依赖入口](../../reproduction/20261129/1p1d/stage_mooncake.py) |
| 10:16–10:20 | 复用 vLLM 的裸地址格式，在期限辅助线程中建立 NPU 上下文 | 单设备对照固定地址和库，只改变辅助线程的 NPU 上下文。将设备绑定放回原有超时函数执行路径，并保留超时 | 无上下文返回 −1，绑定后返回 0，注册和解除内存均通过。两角色已重新启动并进入传输初始化。[补丁](../../reproduction/20261129/1p1d/patch_mooncake_a3.py) · [探针证据](../../reproduction/20261129/1p1d/evidence/sglang-transport-bringup.json) |
| 10:22–10:29 | 修复 A3 V4.1 的 PD 导出，回退 Decode 上的旧 mHC row-shard | A3 类型仅分配 0/1/2 压缩比，C1/C2 KV 与索引、C2 请求状态沿既有实现导出。以空 C128 描述其实际布局，并对意外 C128 报错。TP2/DP8 的 Decode 走已有非分片 mHC 分支 | 上轮两机均越过传输初始化并加载权重。Prefill 的空 C128 访问和 Decode 的旧 TP4/DP4 断言定位完成。补丁离线分支检查通过，两角色重新启动。[池补丁](../../reproduction/20261129/1p1d/patch_a3_v41_pd_pool.py) · [证据](../../reproduction/20261129/1p1d/evidence/sglang-transport-bringup.json) |
| 10:32–10:34 | 重试时改用每代独立运行目录 | G95 映射检查会拒绝复用上一代 rank 回执。重新准备固定源码和负载，再复制已验证的库与补丁，保留旧回执 | 两节点的新运行目录完成准备，使用同一角色配置重新启动。[复现](../../reproduction/20261129/1p1d/README.md) |
| 10:37–10:48 | 区分 KV 区域大小、起址与分配器，Decode 回退旧精确头数限制 | 单设备复用相同 1,126,432,768 字节，比较单一张量和多活跃张量。Decode 按既有分支把 32 个逻辑头填充到 64 | 单个大区域两种分配均可注册。多张量时 expandable 的两个未对齐基址失败，关闭后两基址都通过。Decode 越过 32-head 限制后暴露四槽 FuseEP 限制。[诊断](../../reproduction/20261129/1p1d/evidence/sglang-registration-and-dp8.json) |
| 10:48–10:51 | 关闭 expandable，扩展 Decode 的 FuseEP 容量入口 | 保留 EP16 和最大 DP 行数乘 EP×topk 的边界，允许四或八个非负 CPU token 计数。Prefill 仍使用原四槽适配 | CPU 对照 250 组边界通过。双机重新启动，KV 注册和跨节点业务待核验。[FuseEP 薄补丁](../../reproduction/20261129/1p1d/patch_fuseep_dp8.py) |
| 10:54–11:05 | 将 HIXL 注册范围映射至 NPU 实际分配，同时回退未通过校验的 Decode small-mHC | 找到失败的约 2.2 MB 子分配。根据当前进程 allocator snapshot 合并同一 backing segment 的注册，保留逻辑 KV 地址、长度和状态。Decode 小批次选择原有 mHC 实现 | 单设备两个张量地址均失败，同一 backing segment 地址均成功。双机 Prefill 16 个 rank 将 68 个逻辑区映射到 55 个实际注册区，应用 startup 日志通过。Decode 和生成待验证。[注册与回退证据](../../reproduction/20261129/1p1d/evidence/sglang-registration-and-dp8.json) |
| 11:07–11:11 | 收缩 Decode 预留 KV 池，为草稿图留 HCCL 工作区 | 目标图完成时最少约 1.63 GiB 可用，随后 HCCL 请求 2,148,532,224 字节。Decode token 池上限设为 557056，覆盖每 DP 两条 270336 token 上下文，保留原 Prefill 角色 | 第九代 Decode 与现役第八代 Prefill 进入同一 P/D 组合。有效并发和业务仍待检查。[容量证据](../../reproduction/20261129/1p1d/evidence/sglang-registration-and-dp8.json) |
