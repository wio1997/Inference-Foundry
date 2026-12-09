#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
root=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
preceding=$(realpath -- "$5")
world=${6:-4}
dispatch=${7:-uniform}
[[ "$dispatch" == uniform || ( "$world" == 16 && ( "$dispatch" == mixed || "$dispatch" == prefill ) ) ]]
case "$world" in
    4) devices=0,1,2,3; cpu_slots=8; memory=32g ;;
    16) devices=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15; cpu_slots=24; memory=96g ;;
    *) exit 64 ;;
esac
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
name="task18-deepinfer-w8-packed-nine-${stage##*.}"
cleanup() {
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 15 "$name" >/dev/null || true
    fi
}
finish() {
    local status=$?
    cleanup
    printf '%s\n' "$status" >probe.exit.next
    mv -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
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
sha256sum "$host_runtime/source/deepinfer/ascend_910c/ops/moe_community.py" \
    "$provider/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py" >runtime-sources.sha256

if [[ "$dispatch" == prefill ]]; then
    printf 'waiting-for-preceding-diagnostic\n' >probe.phase
    preceding_pid=$(cat "$preceding/trial.pid")
    deadline=$((SECONDS + 21600))
    until [[ -s "$preceding/trial.exit" ]]; do
        kill -0 "$preceding_pid" 2>/dev/null || [[ -s "$preceding/trial.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 30
    done
    [[ $(cat "$preceding/trial.exit") == 0 && -s "$preceding/native-cold256-sqlite.json" ]] || exit 77
    [[ ! -s "$preceding/active-run.path" || -s "$(cat "$preceding/active-run.path")/container.id" ]] || exit 77
else
    printf 'waiting-cold64\n' >probe.phase
    exec {prior_fd}<"$preceding/candidate.lock"
    flock -s -w 21600 "$prior_fd"
    test -s "$preceding/candidate.exit"
    exec {prior_fd}<&-
fi

source "$root/acquire_910c_node.sh"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
printf 'acquiring-cards\n' >probe.phase
deadline=$((SECONDS + 1800))
until (
    if [[ "$world" == 16 ]]; then
        acquire_910c_node "$pool" npu-before.txt 0 full || exit 73
    else
        acquire_910c_node "$pool" npu-before-card0.txt 0 physical-device 0 || exit 73
        acquire_910c_node "$pool" npu-before-card1.txt 0 physical-device 1 || exit 73
    fi
    [[ -z $(ss -Htan 'sport = :29545 or ( sport >= :62176 and sport <= :62207 )') ]] || exit 73
    trap cleanup EXIT
    mkdir -p ascend triton || exit 1
    printf 'running-device-probe\n' >probe.phase
    timeout --kill-after=30 540 docker run --rm --name "$name" --runtime ascend --network host \
        --security-opt seccomp=unconfined --ulimit core=0:0 --ulimit memlock=-1 --cap-add IPC_LOCK \
        --cpus "$cpu_slots" --memory "$memory" --label task=TASK-18 --label "task18.run=$name" \
        -e "ASCEND_VISIBLE_DEVICES=$devices" -e "TASK18_W8_WORLD=$world" -e "TASK18_W8_DISPATCH=$dispatch" \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        -e HCCL_IF_BASE_PORT=62176 -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=120 \
        -e HCCL_BUFFSIZE=512 -e HCCL_DETERMINISTIC=true -e VLLM_BATCH_INVARIANT=0 \
        -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
        -e ASCEND_PROCESS_LOG_PATH=/test/ascend -e TRITON_CACHE_DIR=/test/triton \
        -e PYTHONPATH=/provider:/deepinfer-source:/flashmla:/python-deps:/test \
        -v "$stage:/test" -v "$host_runtime/source:/deepinfer-source:ro" -v "$provider:/provider:ro" \
        -v "$flashmla:/flashmla:ro" -v "$python_deps:/python-deps:ro" \
        --entrypoint /bin/bash "$image" -lc '
            set -e
            source /usr/local/Ascend/cann-9.2.1/set_env.sh
            source /deepinfer-source/deploy/ascend_910c/performance.env
            vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
            export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
            torch_npu_lib=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec(\"torch_npu\").origin).parent / \"lib\")")
            export LD_LIBRARY_PATH="$vendor/op_api/lib:$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            python3 -B -c "import os, torch, torch_npu; assert torch.npu.device_count() == int(os.environ[\"TASK18_W8_WORLD\"])"
            exec python3 -B -m torch.distributed.run --nproc-per-node="$TASK18_W8_WORLD" --master-addr=127.0.0.1 \
                --master-port=29545 /test/probe_deepinfer_w8_prefill_memory_bounded.py
        ' >probe.jsonl 2>probe.log
); do
    status=$?
    if ((status != 73)) || [[ $(cat probe.phase) == running-device-probe ]]; then exit "$status"; fi
    ((SECONDS < deadline)) || exit 73
    sleep 20
done
