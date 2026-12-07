#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Probe stage required}")
pool=$(realpath -- "${2:?Shared device lock directory required}")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "${3:?Legacy device lock directory required}")
first=${4:?First physical device required}
second=${5:?Second physical device required}
driver=${6:?Device runtime required}
shift 6
probe_args=("$@")
[[ "$driver" == runc || "$driver" == ascend ]]
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
cd "$stage"
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
sha256sum --strict --quiet -c inputs.sha256
source ./acquire_910c_node.sh
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -e probe.exit ]]
finish() { local status=$?; printf '%s\n' "$status" >probe.exit.next; mv -- probe.exit.next probe.exit; }
trap finish EXIT

if [[ "$first" == all && "$second" == all ]]; then
    logical=({0..15})
    lease_seconds=${TASK18_MEGA_MOE_FULL_WAIT_SECONDS:-3600}
    [[ "$lease_seconds" =~ ^[0-9]+$ ]]
    cpu_slots=24
    memory=96g
else
    [[ "$first" =~ ^[0-7]$ && "$second" =~ ^[0-7]$ && "$first" -lt "$second" ]]
    logical=("$((2 * first))" "$((2 * first + 1))" "$((2 * second))" "$((2 * second + 1))")
    lease_seconds=600
    cpu_slots=12
    memory=48g
fi
ranks=${#logical[@]}
visible=$(IFS=,; printf '%s' "${logical[*]}")
devices=(--runtime "$driver")
if [[ "$driver" == runc ]]; then
    for device in "${logical[@]}"; do devices+=(--device "/dev/davinci$device"); done
    devices+=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
        -e "ASCEND_RT_VISIBLE_DEVICES=$visible")
else
    devices+=(-e "ASCEND_VISIBLE_DEVICES=$visible")
fi
name="task18-sglang-megamoe-${stage##*.}"
port_env=()
if [[ -n "${TASK18_MEGA_MOE_HCCL_BASE_PORT:-}" ]]; then
    base_port=$TASK18_MEGA_MOE_HCCL_BASE_PORT
    [[ "$base_port" =~ ^[1-9][0-9]{0,4}$ && "$base_port" -le 65503 ]]
    port_env=(-e "HCCL_IF_BASE_PORT=$base_port")
fi
mkdir -p ascend extension-cache cache
measure() (
    if ((ranks == 16)); then
        acquire_910c_node "$pool" "$stage/npu-before.txt" 0 full || return 73
    else
        acquire_910c_node "$pool" "$stage/npu-first.txt" 0 physical-device "$first" || return 73
        acquire_910c_node "$pool" "$stage/npu-second.txt" 0 physical-device "$second" || return 73
    fi
    if ((${#port_env[@]})); then
        high_port=$((base_port + 31))
        [[ -z $(ss -Htan "sport >= :$base_port and sport <= :$high_port") ]] || return 73
    fi
    printf 'physical %s,%s / logical %s\n' "$first" "$second" "$visible" >selection.txt
    cleanup() {
        if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}}' "$name" 2>/dev/null || true) == "$name" ]]; then
            docker stop --time 10 "$name" >/dev/null || true
        fi
    }
    trap cleanup EXIT
    timeout --kill-after=30 720 docker run --name "$name" --rm --network host \
        --cpus "$cpu_slots" --memory "$memory" --security-opt seccomp=unconfined --cap-add IPC_LOCK --ulimit memlock=-1 \
        --label task=TASK-18 --label "task18.run=$name" "${devices[@]}" \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$stage:/work" \
        -e HCCL_BUFFSIZE=256 -e HCCL_CONNECT_TIMEOUT=120 "${port_env[@]}" \
        -e HCCL_EXEC_TIMEOUT=120 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MAX_JOBS=4 \
        -e ASCEND_PROCESS_LOG_PATH=/work/ascend -e TORCH_EXTENSIONS_DIR=/work/extension-cache \
        -e XDG_CACHE_HOME=/work/cache -e PYTHONDONTWRITEBYTECODE=1 \
        -w /work --entrypoint /bin/bash "$image" -lc '
            set -e
            source /usr/local/Ascend/cann-9.2.0/set_env.sh
            export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            ranks=$1
            shift
            python3 -B - "$ranks" <<"PY"
import json
import sys
import torch
import torch_npu

count = torch.npu.device_count()
print(json.dumps({"visible_devices": count}), flush=True)
wanted = int(sys.argv[1])
if count != wanted:
    raise RuntimeError(f"Expected {wanted} leased logical devices, found {count}")
for index in range(count):
    torch.npu.set_device(index)
    torch.empty(1, device=f"npu:{index}").zero_()
    torch.npu.synchronize()
    print(json.dumps({"device": index, "soc": torch.npu.get_device_name(index)}), flush=True)
PY
            exec python3 -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$ranks" \
                probe_sglang_mega_moe.py --world "$ranks" "$@"
        ' task18-megamoe "$ranks" "${probe_args[@]}" >probe.jsonl 2>probe.log
)

deadline=$((SECONDS + lease_seconds))
while :; do
    status=0
    measure || status=$?
    if ((status != 73)) || [[ -e selection.txt ]]; then exit "$status"; fi
    ((SECONDS < deadline)) || exit 73
    sleep 20
done
