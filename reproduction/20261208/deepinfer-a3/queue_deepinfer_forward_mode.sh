#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
baseline=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
prior=$(realpath -- "$6")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
[[ "$stage" == "$root/log/deepinfer-forward-mode."* ]]
[[ "$baseline" == "$root/deepinfer-pr285/single-run."* ]]
[[ "$prior" == "$root/log/deepinfer-prefill-normalize-candidate.head32."* ]]
test -s "$baseline/aisbench/formal_32768_validated.json"
test -s "$baseline/gpu-memory-utilization.txt"
test -s "$stage/worker.py"

exec {guard_fd}>"$root/log/deepinfer-forward-mode.lock"
flock -n "$guard_fd"
finish() {
    local status=$?
    printf '%s\n' "$status" >"$stage/diagnostic.exit.next"
    mv -f -- "$stage/diagnostic.exit.next" "$stage/diagnostic.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS+43200))
until [[ -s "$prior/dependency.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 60
done

read -r utilization <"$baseline/gpu-memory-utilization.txt"
source "$root/acquire_910c_node.sh"
while ((SECONDS < deadline)); do
    if timeout --kill-after=3 15 npu-smi info >"$stage/npu-wait.txt.next" 2>/dev/null; then
        mv -f -- "$stage/npu-wait.txt.next" "$stage/npu-wait.txt"
        if task18_910c_node_idle "$stage/npu-wait.txt" 16384; then
            status=0
            TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy" \
              TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=90 DEEPINFER_910C_CPU_WV_LAYOUT=1 \
              DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION="$utilization" \
              TASK18_DEEPINFER_PHASE_SECONDS=5400 TASK18_DEEPINFER_RETRY_PROFILES=32768 \
              TASK18_DEEPINFER_SEED_RUN="$baseline" TASK18_DEEPINFER_FORWARD_MODE_OVERLAY="$stage/worker.py" \
              timeout --kill-after=45 16500 bash "$stage/run_deepinfer_pr285_single.sh" "$model" "$pool" || status=$?
            [[ "$status" == 73 ]] || exit "$status"
        fi
    fi
    sleep 60
done
exit 75
