# 2026-11-28 910C SGLang 与优化 vLLM 对比复现

[分支索引](../../README.md) · [结果与适用范围](../../docs/006-qli-fuseep-comparison/README.md) · [前一代依赖归档](../20261116/README.md) · [同日 0.32.0rc1 对照](vllm032rc1/README.md)

| 内容 | 入口 |
| --- | --- |
| 容器、环境变量、挂载与服务实参 | [SGLang](deployment/sglang-docker.json) · [vLLM](deployment/vllm-docker.json) · [vLLM 镜像内源码哈希](deployment/vllm-source-pins.json) |
| 启动与配置核验 | [SGLang 收据](deployment/sglang-startup-gate.json) · [vLLM 收据](deployment/vllm-startup-gate.json) · [SGLang 原件哈希](deployment/sglang-provenance.json) · [vLLM 原件哈希](deployment/vllm-provenance.json) |
| 适配与依赖 | [本轮覆盖文件](runtime/) · [实测及归档文件哈希](runtime-delta.json) · [继承的完整源码与 ABI 配方](../20261116/) |
| 新算子 | [QLI mask 补丁](patches/a3_mode2_mask.patch) · [FuseEP 合并分支补丁](patches/fused_ep_peer_combine_v1.patch) · [CPU 构建](build/build_operators.sh) · [8 个实测文件哈希](replacement-sha256.json) |
| 最小对照 | [QLI 单卡](component/qli_mode2_result.json) · [FuseEP EP16](component/fuseep_peer_result.json) · [构建与计时探针](component/) |
| 权重与精确负载 | [6 个模型控制文件](model-control-hashes.json) · [8 份负载的种子与 SHA-256](dataset-manifest.json) · [16 份 AISBench 配置](runtime/configs/) |
| 成绩与逐请求证据 | [正式结果与延迟](measurement/comparison.json) · [各阶段 / 起止 / 吞吐](measurement/rounds.json) · [证据与离线复算](measurement/README.md) |

## 环境

单台 aarch64 Ascend 910C（Ascend910_9382），8 个物理 NPU、16 个逻辑设备，每逻辑设备 64 GiB。使用 Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8 本地模型，同一份 142 分片权重，Engram 在主机 DRAM。已核对分片索引与大小及 6 个模型控制文件 SHA-256。公开权重 revision、各分片全量 SHA-256、当班频率/功耗与细分 NUMA 测量未取得。

| 镜像 | 固定实测本地 Image ID |
| --- | --- |
| `quay.io/ascend/sglang:cann9.2.0-a3-20261111` | `sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517` |
| `quay.io/ascend/vllm-ascend:v0.30.0rc2-a3` | `sha256:ce42d65b2403992ad2e2b06c61f4f048babb57e455cfe307b018345e36c5e98b` |
| `ghcr.io/aisbench/aisbench_benchmark:v3.1-20261013-master-openeuler22.03-py310-aarch64` | `sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76` |

SGLang 基础代码 `d0e354bb7a0a75f2bd72f3724431198abcd9304b`，运行时加载继承与本轮覆盖。vLLM 基础代码 `ced6857afa0ea7b2e3f0846a62e1394e90f15607`、Ascend 扩展 `8fde6d4e335fe300e2b949aab0e31659cce0811d`，按实测原镜像运行。容器内 CANN、Torch 与 torch_npu 版本及依赖的登记见 [既有环境](../../docs/ENVIRONMENT.md) 和 [vLLM 实际环境](../20261116/native-actual-environment.json)。

## 复现步骤

从本分支固定提交启动。在 aarch64 目标机的授权数据盘任务目录中操作，准备对应镜像与本地同权重。先用现场的共享锁和资源管理取得 16 个逻辑设备、服务端口、通信端口和基准测量锁。两臂串行，每臂使用新运行目录。

以下从 Foundry checkout 根目录执行。示例路径由操作者替换，容器内路径、环境变量和参数由实测 JSON 生成。

```bash
RECIPE="$PWD/reproduction/20261128"
MODEL=/path/to/local-ssd/DeepSeek-V4.1-Flash-1017-w8a8
RUN="$PWD/.work/ascend-910c-sglang"
BENCHMARK_LOCK=/path/to/existing/shared-benchmark.lock
python3 "$RECIPE/reproduce.py" stage --engine sglang --runtime-root "$RUN" --model-path "$MODEL"
python3 "$RECIPE/reproduce.py" build --engine sglang --runtime-root "$RUN" --model-path "$MODEL"
python3 "$RECIPE/reproduce.py" command --engine sglang --runtime-root "$RUN" --model-path "$MODEL" --check-files > "$RUN/start.sh"
bash "$RUN/start.sh" 2>&1 | tee "$RUN/baseline/sglang/server.log"
```

构建步骤复用固定镜像中的 ABI 输入与原 A3 `opc` 入口。新种类的四个设备对象与对应 JSON 在 CPU 容器编译，记录实际重建哈希并检查 ABI/元数据。结果写进任务运行目录，原厂系统 OPP 不参与写入。启动命令验证源/数据/模型控制和重建产物哈希。命令生成器与构建程序都不认领资源。

启动后用已有启动核验确认实际有效配置和独占设备，待服务就绪，在另一终端运行。下面的驱动会检查镜像、挂载、模型及数据哈希、设备归属、正式前 16 个 worker 的 QLI 预热检查，并逐阶段校验原始请求和 SQLite 时钟。

```bash
python3 "$RUN/run_benchmark.py" --engine sglang --runtime-root "$RUN" --model-path "$MODEL"
python3 "$RUN/run_benchmark.py" --engine sglang --runtime-root "$RUN" --model-path "$MODEL" \
  --benchmark-lock "$BENCHMARK_LOCK" --execute
```

等自有 SGLang 服务和客户端退出并重新协调资源，运行 vLLM 原镜像。两臂命令使用同一协议。

```bash
RUN="$PWD/.work/ascend-910c-vllm"
python3 "$RECIPE/reproduce.py" stage --engine vllm --runtime-root "$RUN" --model-path "$MODEL"
python3 "$RECIPE/reproduce.py" command --engine vllm --runtime-root "$RUN" --model-path "$MODEL" --check-files > "$RUN/start.sh"
bash "$RUN/start.sh" 2>&1 | tee "$RUN/baseline/vllm/server.log"
# 服务就绪后在另一终端执行
python3 "$RUN/run_benchmark.py" --engine vllm --runtime-root "$RUN" --model-path "$MODEL" \
  --benchmark-lock "$BENCHMARK_LOCK" --execute
```

输出在运行目录的 `results/<engine>/<run-id>/`。每档先 16 条独立预热，再 32 条正式，两阶段开始前清空服务前缀缓存。实际输入 32768、65536、131072、262144，实际输出 1024，C16，流式，temperature 0、ignore_eos、min_tokens 1024，配置 retry=1，客户端阶段 1200 s、全臂 3600 s。可用驱动 `--profiles` 执行同一配置的单档核验。主对比以四档原顺序、完整成功和官方墙时验收。

便携入口已在 CPU 上验证文件准备、启动参数生成、AISBench dry run 及八份数据的无损校验。此次入仓沿用本轮设备验证结果，便携配方合并后的上板重建、跨批稳定性和整模精度仍待验证。镜像、模型权重、完整原始文本和 SQLite 大包由测量资料保管方掌握。

## 离线复核本次实测

```bash
python3 reproduction/20261128/measurement/evidence/recompute.py
```
