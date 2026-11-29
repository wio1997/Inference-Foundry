# 2026-11-28 910C 四提案 SGLang 和 FlashComm1 vLLM 复现

[四档验收](../../../docs/008-width4-steady-comparison/README.md) · [优化时间线](../../../docs/008-width4-steady-comparison/timeline.md) · [继承的环境和算子构建](../README.md)

| 工件 | 入口 |
| --- | --- |
| 实际 Docker argv、环境及挂载 | [SGLang](deployment/sglang-docker.json) · [vLLM](deployment/vllm-docker.json) |
| 准备、就绪和压测 | [准备和启动生成](reproduce.py) · [有效配置与真实生成检查](check_ready.py) · [SGLang](runtime/run_benchmark_sglang.py) · [vLLM](runtime/run_benchmark_vllm.py) · [编译观测](runtime/steady_activity.py) |
| 版本与配置依据 | [共享条件和软件栈](deployment/alignment-contract.json) · [稳态 vLLM 筛选](deployment/steady-contract.json) · [两臂生效参数](deployment/effective-config.json) · [实际启动原件 SHA](deployment/) |
| 数据与算子源码 | [数据集](../dataset-manifest.json) · [16 份 AISBench 配置](../runtime/configs/) · [权重控制文件](../model-control-hashes.json) · [运行时源码](../runtime/) · [QLI/FuseEP 补丁](../patches/) |
| 最新四档 | [正式结果](measurement/comparison.json) · [逐阶段 UTC 起止](measurement/rounds.json) · [脱敏逐请求时钟、官方 CSV/JSON 和原件 SHA](measurement/evidence/) |
| 筛选、采集与回退 | [诊断及证据摘要](measurement/diagnostic-evidence.json) · [排除的编译窗口](measurement/compile-affected-attempts.json) · [诊断补丁](diagnostic-source/) |

## 环境与启动

使用单台 aarch64 Ascend 910C，8 个物理 NPU、16 个 64 GiB 逻辑设备，两臂同一 Eco-Tech DeepSeek-V4.1-Flash-1017-w8a8 权重，Engram 放主机 DRAM。核验 142 个分片在位和 6 个模型控制文件 SHA-256。上游不可变权重 revision 与分片全量 SHA-256 尚未取得。镜像 ID、tag、CANN、Torch、Triton 和固定源码沿用 [0.32.0rc1 环境表](../vllm032rc1/README.md#前置准备)。

按现场规则锁定 16 个逻辑设备、服务端口及 benchmark 锁，两臂串行，各用独立运行目录。首次执行需要准备固定镜像、权重及 SGLang CPU 构建所用的 0.30.0rc2 donor 镜像。GitHub 复现入口整理自实测 argv、准备流程及驱动，离线验证了命令和数据；由此入口新建环境的真机复跑待验证。

```bash
RECIPE="$PWD/reproduction/20261128/width4-steady"
MODEL=/path/to/DeepSeek-V4.1-Flash-1017-w8a8
BENCHMARK_LOCK=/path/to/existing/shared-benchmark.lock
ENGINE=vllm
RUN="$PWD/.work/width4-steady-$ENGINE"
CONTAINER="comparison-$ENGINE-910c"

python3 "$RECIPE/reproduce.py" stage --engine "$ENGINE" --runtime-root "$RUN" --model-path "$MODEL"
# SGLang 一臂在对应 RUN 中先执行
# python3 "$RECIPE/reproduce.py" build --engine sglang --runtime-root "$RUN" --model-path "$MODEL"
python3 "$RECIPE/reproduce.py" command --engine "$ENGINE" --runtime-root "$RUN" --model-path "$MODEL" --name "$CONTAINER" --check-files > "$RUN/start.sh"
bash "$RUN/start.sh" 2>&1 | tee "$RUN/baseline/$ENGINE/server.log"
```

另一终端使用同一组变量。先核查有效配置和真实生成，再打印计划并执行压测。vLLM 完成后正常停止所起容器，确认设备释放后将 ENGINE 改为 sglang，重新设置 RUN 和 CONTAINER，并按上述步骤构建、启动和压测。

```bash
python3 "$RECIPE/check_ready.py" --engine "$ENGINE" --container "$CONTAINER"
python3 "$RUN/run_benchmark.py" --engine "$ENGINE" --runtime-root "$RUN" --model-path "$MODEL" --server-container "$CONTAINER"
python3 "$RUN/run_benchmark.py" --engine "$ENGINE" --runtime-root "$RUN" --model-path "$MODEL" \
  --server-container "$CONTAINER" --benchmark-lock "$BENCHMARK_LOCK" --execute
```

复用固定请求，32K、64K、128K、256K 输入，1024 输出、C16。每档 16 条预热和 32 条正式，每阶段清前缀缓存。启动后按实际 server_info 核验 vLLM 的 FlashComm1、SWA、all-to-all 与 cap4，SGLang 的 DSpark 四提案、五验证 token。压测驱动保留编译活动影响的尝试，并按原实测各臂的有限重试规则接续。只有独占检查、token 数、SQLite 时钟和编译观测均合格的窗口计分。SGLang 正式前还在 16 个 worker 校验 QLI。历史结果的 SGLang 32K 与长档来自两次启动，实测 argv 归一化后一致。vLLM 复用同机先测且已冻结的稳态对照。

## 离线复算

```bash
python3 reproduction/20261128/width4-steady/measurement/evidence/recompute.py
```

覆盖 16 个阶段、384 条请求及官方汇总。仓内保留逐条脱敏时钟、输入指纹和原件摘要。完整请求正文、生成原文、SQLite、进程日志及设备 trace 由测量资料保管方留存。各档有一个合格正式批次，跨批重复性与整模生成质量待验证。
