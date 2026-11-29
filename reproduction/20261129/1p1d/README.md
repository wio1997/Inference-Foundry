# 2026-11-29 双机 1P1D 复现

[阶段结果](../../../docs/009-dsv41-1p1d/README.md) · [调整记录](../../../docs/009-dsv41-1p1d/timeline.md) · [脱敏现场摘要](evidence/preflight.json) · [vLLM DP4 匹配 argv](evidence/native-matched-argv.json) · [vLLM D8 参考 argv](evidence/native-argv.json) · [SGLang 原路由 argv](evidence/sglang-performance-argv.json) · [SGLang 轮询 Prefill argv](evidence/sglang-round-robin-prefill-argv.json)

## 两机环境与参数

需要两台各有 16 个可独占逻辑设备的 aarch64 Ascend 910C，节点间服务网和设备传输网互通。模型为 Eco-Tech DeepSeek-V4.1-Flash-1017-w8a8，Engram 保留主机 DRAM，权重目录只读。镜像 ID 和控制文件核对范围见 [现场摘要](evidence/preflight.json) 与 [单机环境](../../20261128/vllm032rc1/README.md)。SGLang 双角色已通过权重加载、KV 交接和正式 AISBench。

| 参数 | vLLM 启动配置 | SGLang 复现配置 |
| --- | --- | --- |
| Prefill | DP4×TP4、EP16、eager、8192 token 调度预算、每 DP 4 请求 | TP16、DP attention 4、EP16、8192 token 实际 chunk、归档 QLI 和 FuseEP、总请求上限 16 |
| Decode | 已测参考为 DP8×TP2。匹配臂采用 DP4×TP4、EP16、`FULL_DECODE_ONLY`、512 token 调度预算、每 DP 4 请求 | 匹配臂 TP16、DP attention 4、EP16、总请求上限 16 |
| 公用 | 270336 context，BF16 KV，128 token 页，显存比例参数 0.93 | 相同数值配置，实际 KV 容量按角色记录 |
| DSpark | 5 个草稿 token | 4 个提案、5 个验证 token |
| P 到 D | MooncakeHybridConnector，FlashComm1 开启，All2All 后端沿用 `allgather_reducescatter`，SWA bounded replay 关闭 | Mooncake 0.3.13 的 Ascend 传输，静态验证，原路由引导端口 19410，轮询路由 19411 |

## 准备资产

以下在每台目标机的 Bash 中执行。`REPO` 指向本分支检出目录，`WORK` 为该角色的独立运行目录，`MODEL` 指向模型根目录。准备脚本使用 Python 3.11 或更新版本。

SGLang 每次启动都从新运行目录准备资产。已有运行目录中的映射回执和校验记录对应原有进程代次，重试时保留这些记录并为新代次重新执行 `stage`。

```bash
: "${REPO:?设置仓库检出目录}" "${WORK:?设置本节点运行目录}" "${MODEL:?设置模型权重目录}"
PD="$REPO/reproduction/20261129/1p1d"
ARCHIVE="$REPO/reproduction/20261128/width4-steady"
RUNTIME="$WORK/staged-sglang"
python3 "$ARCHIVE/reproduce.py" stage --engine sglang --runtime-root "$RUNTIME" --model-path "$MODEL"
```

`assets-state.json` 应显示 `datasets_staged: true`。阶段使用八份固定数据，输入四档为 32K、64K、128K、256K，输出 1024 token，并发 16。每档读取 16 条独立预热和 32 条正式输入。

已持有与归档相同的算子工件时，将 `BINARY_RUNTIME` 指向包含这些提供方目录的历史运行目录。安装入口在复制前和复制后逐一核对 23 个 SHA-256。

```bash
: "${BINARY_RUNTIME:?设置已核对的算子目录}"
python3 "$PD/stage_verified_binaries.py" --source-runtime "$BINARY_RUNTIME" --target-runtime "$RUNTIME"
```

从源码构建可走下面的归档入口。需要固定 SGLang 镜像与 donor 镜像。可通过 `SGLANG_PATCHELF_FILE` 只读挂载一份与镜像兼容的 aarch64 `patchelf` 可执行文件。如果构建已中止并留下 donor 残留，应从干净检出和新运行目录重试。当前现场的首次构建因缺少该工具中止，实测准备阶段复用了 SHA 全部匹配的历史二进制。源码构建沿用自己的 `rebuilt-binary-hashes.json` 和 `operator-build-hashes.json`，并在启动后验证实际 provider。

```bash
python3 "$ARCHIVE/reproduce.py" build --engine sglang --runtime-root "$RUNTIME" --model-path "$MODEL"
```

SGLang 的 DSpark PD 校验要求支持的后端。以下从固定镜像准备 Mooncake 依赖和初始化线程补丁，在 P/D 两台宿主分别执行。脚本核对 donor 二进制和原始模块 SHA，补丁放在当前运行目录，启动时只读挂载。

```bash
python3 "$PD/stage_mooncake.py" --runtime "$RUNTIME"
mkdir -p "$RUNTIME/mooncake-patch"
docker run --rm --network none --runtime runc --cpus 1 --memory 1g \
  --mount "type=bind,src=$RUNTIME/mooncake-patch,dst=/out" --entrypoint cp \
  sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
  /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py /out/base.py
python3 "$PD/patch_mooncake_a3.py" --source "$RUNTIME/mooncake-patch/base.py" \
  --output "$RUNTIME/mooncake-patch/mooncake_transfer_engine.py"
python3 "$PD/patch_a3_v41_pd_pool.py" --source "$RUNTIME/compat/runtime/g31/a3_v41_pool_candidate.py" \
  --output "$RUNTIME/mooncake-patch/a3_v41_pool_candidate.py"
docker run --rm --network none --runtime runc --cpus 1 --memory 1g \
  --mount "type=bind,src=$RUNTIME/mooncake-patch,dst=/out" --entrypoint cp \
  sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
  /sgl-workspace/sglang/python/sglang/srt/disaggregation/mooncake/conn.py /out/conn_base.py
python3 "$PD/patch_mooncake_segments.py" --source "$RUNTIME/mooncake-patch/conn_base.py" \
  --output "$RUNTIME/mooncake-patch/conn_a3_segments.py"
python3 "$PD/patch_prefill_histogram_cache.py" \
  --source "$RUNTIME/continuation_G95_replica_model_fix_20261115/candidate/fuseep_dsv41.py" \
  --output "$RUNTIME/mooncake-patch/fuseep_prefill_cache.py"
```

## 部署角色

在每台宿主设置 `ROLE` 为 `prefill` 或 `decode`，`LOCAL_IP` 为本机服务地址，`P_IP` 为 Prefill 服务地址，`NIC` 为承载它的接口。`POOL_LOCK_DIR` 和 `LEGACY_LOCK_DIR` 指向集群已有的本节点锁目录，文件名约定分别为设备数字和 `device-N.lock`。

```bash
: "${ROLE:?}" "${LOCAL_IP:?}" "${P_IP:?}" "${NIC:?}" "${POOL_LOCK_DIR:?}" "${LEGACY_LOCK_DIR:?}"
case "$ROLE" in
  prefill)
    SG_ATTEMPT=sglang13
    SG_ROUTE=(--prefill-load-balance round_robin --prefill-bootstrap-port 19411)
    ;;
  decode)
    SG_ATTEMPT=sglang10
    SG_ROUTE=()
    ;;
esac
python3 "$PD/sglang_pd.py" --recipe "$ARCHIVE" --runtime "$RUNTIME" --model "$MODEL" \
  --role "$ROLE" --ip "$LOCAL_IP" --prefill-ip "$P_IP" --nic "$NIC" --attempt "$SG_ATTEMPT" --backend mooncake \
  --mooncake-patch "$RUNTIME/mooncake-patch/mooncake_transfer_engine.py" \
  --a3-pd-pool-patch "$RUNTIME/mooncake-patch/a3_v41_pool_candidate.py" \
  --plain-static-memory --disable-expandable-segments \
  --mooncake-segment-patch "$RUNTIME/mooncake-patch/conn_a3_segments.py" \
  --prefill-fuseep-patch "$RUNTIME/mooncake-patch/fuseep_prefill_cache.py" \
  --decode-dp-size 4 --prefill-hccl-buffsize 512 "${SG_ROUTE[@]}" > "$WORK/sglang-role.json"
python3 "$PD/native_pd.py" --role "$ROLE" --ip "$LOCAL_IP" --nic "$NIC" \
  --decode-dp-size 4 --prefill-hccl-buffsize 512 > "$WORK/vllm-ranks.json"
```

先跑 vLLM。以下 `run_role.py` 在每台宿主的专用终端运行，保留实例 `state.json`、真实 `docker-argv.json` 和 rank 日志。

```bash
ATTEMPT=native3
python3 "$PD/run_role.py" --root "$WORK" --model "$MODEL" --role "$ROLE" --ip "$LOCAL_IP" --nic "$NIC" \
  --attempt "$ATTEMPT" --pool-lock-dir "$POOL_LOCK_DIR" --legacy-lock-dir "$LEGACY_LOCK_DIR" \
  --decode-dp-size 4 --prefill-hccl-buffsize 512
```

两机均写入 `locks-held` 后，在各宿主的第二终端 `touch "$WORK/runs/foundry-pd-$ATTEMPT-$ROLE/start"`。若任一侧锁失败，在已认领的任务目录写 `cancel`，保留 `state.json` 继续核对占用。全部测完后在两角色各自 `runs` 目录写入 `cancel`，核实角色容器已退出和设备释放后再起 SGLang。SGLang 使用同一命令并指定 `ATTEMPT="$SG_ATTEMPT"`，再加 `--argv "$WORK/sglang-role.json"`。

## 代理与测量

在 P 宿主使用 vLLM 镜像中的 `examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py` 起任务代理。匹配组合指定 P 和 D 各 4 个 API 端点（端口 19100–19103），代理绑定 `127.0.0.1:19180`。已测 D8 参考的独立 argv 保留在 [现场记录](evidence/native-argv.json)。SGLang 使用 `python3 -m sglang_router.launch_router --pd-disaggregation`，传入 P/D 的 19400 端口，代理同样绑定 P 宿主回环地址。每侧检查当前代所有 API 及设备归属，从代理 `/v1/models` 读真实模型 ID，验证请求经 P 到 D 传输 KV 并成功生成 token，再开始 AISBench。

以下在 P 宿主启动 vLLM 代理，`D_IP` 为 Decode 服务地址，`ATTEMPT` 为当前 Prefill 运行代次。

```bash
: "${P_IP:?}" "${D_IP:?}" "${ATTEMPT:?}"
docker exec -d "foundry-pd-$ATTEMPT-prefill" bash -lc \
  'exec python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py "$@" >>/task/proxy.log 2>&1' \
  pd-proxy --host 127.0.0.1 --port 19180 \
  --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" --prefiller-ports 19100 19101 19102 19103 \
  --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
  --decoder-ports 19100 19101 19102 19103 --max-retries 1
curl --noproxy '*' --fail http://127.0.0.1:19180/healthcheck
```

以下在 SGLang 两个角色 API 就绪后从 P 宿主启动代理。Prefill 的第二个参数传引导端口。

```bash
docker exec -d foundry-pd-sglang13-prefill bash -lc \
  'exec python3 -m sglang_router.launch_router "$@" >>/task/proxy.log 2>&1' \
  pd-proxy --pd-disaggregation --host 127.0.0.1 --port 19480 \
  --prefill "http://$P_IP:19400" 19411 --decode "http://$D_IP:19400"
```

以下示例在 P 宿主执行原生臂。`BENCHMARK_LOCK` 使用该环境已有的共享压测锁。前缀缓存清理应覆盖 4 个 vLLM P API，D 在该角色配置下关闭前缀缓存。SGLang 使用 `--engine sglang --proxy-port 19480`，`--reset-endpoint` 指向需要清理的 SGLang 角色 API。

```bash
: "${BENCHMARK_LOCK:?设置已有压测锁的路径}"
python3 "$PD/pd_benchmark.py" --runtime "$RUNTIME" --model "$MODEL" --engine vllm --proxy-port 19180 \
  --benchmark-lock "$BENCHMARK_LOCK" \
  --reset-endpoint "http://$P_IP:19100" --reset-endpoint "http://$P_IP:19101" \
  --reset-endpoint "http://$P_IP:19102" --reset-endpoint "http://$P_IP:19103"
```

```bash
python3 "$PD/pd_benchmark.py" --runtime "$RUNTIME" --model "$MODEL" --engine sglang --proxy-port 19480 \
  --benchmark-lock "$BENCHMARK_LOCK" --reset-endpoint "http://$P_IP:19400"
```

使用 [角色证据脚本](pd_role_evidence.py) 记录两机的运行代次、设备归属、编译缓存和日志。时间窗内存在编译、权重加载、设备混用、失败请求、长度不符或 KV 交接失败的批次保留原件并排除计分。`pd-results` 内保留 AISBench 原始数据、长度和 SQLite 时钟核对、输出吞吐、平均与 P99 TTFT/TPOT。判断反超时使用两臂相同负载和有效稳态批次，记录小差异的自然波动与各档取舍。

32K 两臂按同配置各保留两个有效批次。汇总吞吐按两批输出 token 数之和除以两批计分时长之和，另列批次范围。跨批均值可按请求数加权，P99 保留各批数值，合并 P99 时从逐请求数据重新计算。长档每臂先取得一个有效计分批次。

本次保留五个 SGLang 和五个 vLLM 合格计分批次及各自的预热。离线核验使用固定负载、原始 AISBench 汇总和 SQLite 时钟，原件内容由资料保管方留存，SHA 与复算回执见 [证据索引](evidence/matched-raw-audit.json)。[主对照结果](../../../docs/009-dsv41-1p1d/README.md) 汇总四档吞吐及延迟取舍。

跨节点采集时可添加 `--formal-gate-dir "$WORK/evidence/phase-gates" --hold-after-formal`。在该目录见到 `formal_N/result_path` 时采集正式前快照并写入 `formal_N/start`。见到 `formal_N/done` 时采集正式后快照，再写入 `formal_N/continue`。每次等待上限为 300 秒，阶段中止的已写文件仍留存。

跑原路由时，使用 `SG_ATTEMPT=sglang12`、`SG_ROUTE=()` 渲染 Prefill，代理改用对应容器和引导端口 19410。两种配方使用独立的 Prefill 运行目录。切回轮询后，在 Prefill 的 `/server_info` 核对 `load_balance_method=round_robin`、`attn_dp_size=4` 和 `chunked_prefill_size=8192`。Decode 对新的 bootstrap 地址查询 Prefill rank。轮询实测按 `--profiles 32768 131072` 和 `--profiles 65536 262144` 分两组执行，使用不同的正式 gate 目录和原路由的同一组固定请求。
