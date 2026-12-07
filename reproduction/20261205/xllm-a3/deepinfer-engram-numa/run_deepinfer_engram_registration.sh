#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
root=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
nodes=${5:?NUMA node list required}
physical=${6:-0}
mode=${7:-bf16}
[[ "$physical" =~ ^[0-7]$ && ( "$mode" == bf16 || "$mode" == int8-two-rank ) ]]
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
name="task18-deepinfer-engram-numa-${stage##*.}"
finish() {
    local status=$?
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 15 "$name" >/dev/null || true
    fi
    printf '%s\n' "$status" >registration.exit.next
    mv -- registration.exit.next registration.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet registration-inputs.sha256
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
work="$root/deepinfer-pr285"
read -r host_runtime <"$work/host-runtime-moe-layout-ready.txt"
read -r flashmla <"$work/flashmla-runtime-ready.txt"
read -r python_deps <"$work/python-deps-ready.txt"
read -r provider <"$root/log/active-deepinfer-pr285-provider-binding-build.txt"
[[ "$host_runtime" == "$work/host-runtime."* && -s "$host_runtime/cpu-import.json" ]]
[[ "$flashmla" == "$work/flashmla-runtime."* && -s "$flashmla/flash_mla/flash_mla_interface.py" ]]
[[ "$python_deps" == "$work/python-deps."* && -s "$python_deps/tile_kernels/__init__.py" ]]
[[ "$provider" == "$work/operator-build."* && -s "$provider/provider-abi-registration.json" ]]
sha256sum "$host_runtime/source/deepinfer/ascend_910c/runtime/engram_shared.py" \
    "$provider/vllm_ascend/models/deepseek_v41/engram/npu.py" >runtime-sources.sha256
visible=$((2 * physical))
overlay=()
cpu_slots=2
memory=4g
if [[ "$mode" == int8-two-rank ]]; then
    python3 -B prepare_engram_numa_overlay.py \
        "$host_runtime/source/deepinfer/ascend_910c/runtime/engram_shared.py" "$stage/engram_shared.py"
    sha256sum "$stage/engram_shared.py" >overlay.sha256
    overlay=(-v "$stage/engram_shared.py:/deepinfer-source/deepinfer/ascend_910c/runtime/engram_shared.py:ro")
    visible+=",$((2 * physical + 1))"
    cpu_slots=4
    memory=8g
fi

source "$root/acquire_910c_node.sh"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
acquire_910c_node "$pool" npu-before.txt 90 physical-device "$physical"
mkdir -m 700 -p ascend triton
timeout --kill-after=15 240 docker run --rm --name "$name" --runtime ascend --network none \
    --security-opt seccomp=unconfined --cap-add IPC_LOCK --ulimit memlock=-1 \
    --cpus "$cpu_slots" --memory "$memory" --shm-size 512m --label task=TASK-18 --label "task18.run=$name" \
    -e "ASCEND_VISIBLE_DEVICES=$visible" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 -e GLOO_SOCKET_IFNAME=lo \
    -e ASCEND_PROCESS_LOG_PATH=/test/ascend -e TRITON_CACHE_DIR=/test/triton \
    -e PYTHONPATH=/provider:/deepinfer-source:/flashmla:/python-deps:/test \
    -v "$stage:/test" -v "$host_runtime/source:/deepinfer-source:ro" -v "$provider:/provider:ro" \
    -v "$flashmla:/flashmla:ro" -v "$python_deps:/python-deps:ro" "${overlay[@]}" \
    --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann-9.2.1/set_env.sh
        vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        torch_npu_lib=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec(\"torch_npu\").origin).parent / \"lib\")")
        export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        export LD_LIBRARY_PATH="$vendor/op_api/lib:$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        if [[ "$2" == int8-two-rank ]]; then
            exec python3 -B -m torch.distributed.run --nproc-per-node=2 --master-addr=127.0.0.1 \
                --master-port=29537 /test/probe_engram_int8_two_ranks.py "$1"
        fi
        exec python3 -B /test/probe_deepinfer_engram_registration.py "$1"
    ' task18 "$nodes" "$mode" >registration.log 2>&1
