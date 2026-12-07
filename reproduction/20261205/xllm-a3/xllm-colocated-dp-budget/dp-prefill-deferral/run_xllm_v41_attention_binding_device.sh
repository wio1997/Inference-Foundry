#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
legacy=$(realpath -- "$3")
cd -- "$stage"
sha256sum --check --quiet full-device-provider.sha256
test -s native-build/ascendc_opp/xllm_kernel_math/op_impl/cpu/config/cust_aicpu_kernel.json
exec {guard}>device-probe.lock
flock -n "$guard"
local_tools="$stage"
source "$stage/acquire_910c_node.sh"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
finish() {
    local status=$?
    printf '%s\n' "$status" >device-probe.exit.next
    mv -f device-probe.exit.next device-probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

selected=''
deadline=$((SECONDS + 5400))
until [[ -n "$selected" ]]; do
    if npu-smi info >device-wait.txt; then
        for physical in 0 1 2 3 4 5 7; do
            grep -Eq "No running processes found in NPU $physical[[:space:]]*\|" device-wait.txt || continue
            if TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$stage/npu-$physical.before.txt" 0 physical-device "$physical"; then
                selected="$physical"
                break
            fi
        done
    fi
    [[ -z "$selected" ]] || break
    (( SECONDS < deadline )) || exit 73
    sleep 45
done
logical=$(npu-smi info -m | awk -v p="$selected" '$1 == p && $3 ~ /^[0-9]+$/ {print $3;exit}')
[[ "$logical" =~ ^[0-9]+$ && "$logical" != 12 ]]
printf '%s %s\n' "$selected" "$logical" >device-selection.txt
mkdir -p ascend-device

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
name="task18-v41-attention-${stage##*.}"
timeout --kill-after=20 240 docker run --rm --name "$name" --label task=TASK-18 --label "task18.run=$name" \
    --runtime ascend --security-opt seccomp=unconfined --network none --cpus 4 --memory 8g \
    -e "ASCEND_VISIBLE_DEVICES=$logical" -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_PROCESS_LOG_PATH=/probe/ascend-device \
    -v "$stage:/probe" --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.3.0/set_env.sh
        vendor=/probe/native-build/ascendc_opp/xllm_kernel
        aicpu_vendor=/probe/native-build/ascendc_opp/xllm_kernel_math
        export ASCEND_CUSTOM_OPP_PATH="$vendor:$aicpu_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        python3 -B /probe/probe_xllm_v41_attention_binding_device.py \
            /probe/native-build/task18_xllm_v41_attention.so > /probe/device-verified.json.next
        mv -f /probe/device-verified.json.next /probe/device-verified.json
    ' >device-probe.container.log 2>&1
