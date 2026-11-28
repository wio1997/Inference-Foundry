# 2026-11-28 910C 与 vLLM-Ascend 0.32.0rc1 A3 复现

[结果、口径与边界](../../../docs/007-vllm032rc1-comparison/README.md) · [继承的 SGLang 与算子编译配方](../README.md) · [分支索引](../../../README.md)

| 内容 | 入口 |
| --- | --- |
| 实测 Docker 命令、环境与挂载 | [SGLang](deployment/sglang-docker.json) · [vLLM](deployment/vllm-docker.json) |
| 便携准备、启动与验收源码 | [准备和命令生成](reproduce.py) · [服务检查及真实生成](check_ready.py) · [实测压测驱动](runtime/run_benchmark.py) |
| 镜像版本、共享条件和框架差异 | [对齐清单](alignment-contract.json) · [vLLM 有效编译字段](deployment/vllm-extra-expected.json) |
| 数据、权重控制与算子 | [数据集清单](../dataset-manifest.json) · [16 份 AISBench 配置](../runtime/configs/) · [权重控制文件](../model-control-hashes.json) · [两项算子补丁](../patches/) · [历史真机组件证据](../component/) |
| 双臂正式结果与原件校验链 | [正式汇总](measurement/comparison.json) · [16 个阶段及起止](measurement/rounds.json) · [逐请求与官方结果](measurement/evidence/) · [原件及归档件哈希](measurement/evidence/manifest.json) |
| 启动失败和显存切换记录 | [运行边界与各阶段原件摘要](measurement/run-boundaries.json) · [SGLang 真实生成](deployment/sglang-generation-gate.json) · [vLLM 真实生成](deployment/vllm-generation-gate.json) |

## 前置准备

同一 aarch64 Ascend 910C 节点，8 个物理 NPU、16 个 64 GiB 逻辑设备。使用同一 Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8 权重，Engram 放主机 DRAM。核对 142 个分片在位及 6 个模型控制文件的 SHA-256。分片全量 SHA-256 和上游不可变权重 revision 待核实。

固定实测镜像如下。SGLang CPU 构建还需要前一归档中固定的 0.30.0rc2 donor 镜像作为编译输入。

| 用途 | Tag | 固定本地镜像 ID |
| --- | --- | --- |
| SGLang | quay.io/ascend/sglang:cann9.2.0-a3-20261111 | sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 |
| vLLM | quay.io/ascend/vllm-ascend:v0.32.0rc1-a3 | sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c |
| AISBench | ghcr.io/aisbench/aisbench_benchmark:v3.1-20261013-master-openeuler22.03-py310-aarch64 | sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76 |

vLLM 实际包版本 0.32.0+empty，提交 5df63a7203cdb9328d824a27b682e77c7b9928be。Ascend 扩展 0.32.0rc1，提交 24487f4f48ee99cf45d86d1c504e645549b8c1ef。Torch 2.10.0+cpu、torch-npu 2.10.0.post7、Triton Ascend 3.6.0.post2。CANN 启动优先使用镜像中的 cann 环境入口，回退路径为 cann-9.2.1。环境与有效参数记录均对应固定镜像。

## 串行复现

从 Foundry checkout 根目录执行。示例使用任务目录与真实权重路径。先按现场共享机制独占 16 个逻辑设备、端口和 benchmark 锁。先启动 vLLM，完成后释放容器及设备，再启动 SGLang。SGLang 使用独立运行目录，重建依赖时运行本目录的 build 命令。

~~~bash
RECIPE="$PWD/reproduction/20261128/vllm032rc1"
MODEL=/path/to/DeepSeek-V4.1-Flash-1017-w8a8
RUN="$PWD/.work/aligned-vllm032rc1"
BENCHMARK_LOCK=/path/to/existing/shared-benchmark.lock
ENGINE=vllm
CONTAINER="comparison-$ENGINE-032rc1"

python3 "$RECIPE/reproduce.py" stage --engine "$ENGINE" --runtime-root "$RUN" --model-path "$MODEL"
# SGLang 一臂在独立 RUN 中增加这一条
# python3 "$RECIPE/reproduce.py" build --engine sglang --runtime-root "$RUN" --model-path "$MODEL"
python3 "$RECIPE/reproduce.py" command --engine "$ENGINE" --runtime-root "$RUN" --model-path "$MODEL" --name "$CONTAINER" --check-files > "$RUN/start.sh"
bash "$RUN/start.sh" 2>&1 | tee "$RUN/baseline/$ENGINE/server.log"
~~~

服务完成初始化后，在另一终端设置同一组变量并运行。结果写入运行目录的 results/<engine>/<run-id>/。

~~~bash
python3 "$RECIPE/check_ready.py" --engine "$ENGINE" --container "$CONTAINER"
python3 "$RUN/run_benchmark.py" --engine "$ENGINE" --runtime-root "$RUN" --model-path "$MODEL" --server-container "$CONTAINER"
python3 "$RUN/run_benchmark.py" --engine "$ENGINE" --runtime-root "$RUN" --model-path "$MODEL" \
  --server-container "$CONTAINER" --benchmark-lock "$BENCHMARK_LOCK" --execute
~~~

SGLang 一臂使用 ENGINE=sglang、独立 RUN 和容器名。驱动每阶段检查卡归属与官方请求量，SGLang 正式前另校验 16 个 worker 的 QLI 输出。两边每档独立 16 次预热、32 次正式，阶段前清空服务前缀缓存。正式窗口保留原始输入、输出、并发与 SQLite 时钟验收。

首次切换出现显存回收尚未满足阈值，vLLM 已正常退场。原测复核后重新取得同机共享锁，沿用原 vLLM 结果，仅启动 SGLang。前两臂的编译缓存、准备耗时与冷启动均位于正式计分之外。 [运行边界](measurement/run-boundaries.json)

## 离线复算

~~~bash
python3 reproduction/20261128/vllm032rc1/measurement/evidence/recompute.py
~~~

归档复算覆盖 16 阶段 384 条请求与全部官方汇总。便携入口完成本地源码、实际启动命令、有效配置、16 条客户端命令和数据哈希核验，合并后的便携配方待目标机独立复跑。整模生成质量和跨批稳定性待验证。完整原始请求文本、日志和 SQLite 由资料保管方留存。
