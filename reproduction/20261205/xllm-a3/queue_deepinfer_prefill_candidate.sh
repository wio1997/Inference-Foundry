#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -- "$1")
baseline=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
prior=${6:-}
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
candidate_env=()
queue_lock=deepinfer-prefill-normalize-candidate
if [[ -n "${TASK18_DEEPINFER_YOCO_KEEP_TOKENS:-}" ]]; then
    [[ "$stage" == "$root/log/deepinfer-yoco-compact."* ]]
    candidate_env+=("TASK18_DEEPINFER_YOCO_KEEP_TOKENS=$TASK18_DEEPINFER_YOCO_KEEP_TOKENS")
    queue_lock=deepinfer-yoco-compact-candidate
else
    [[ "$stage" == "$root/log/deepinfer-prefill-normalize-candidate."* ]]
    test -s "$stage/attention_prefill.py"
    candidate_env+=("TASK18_DEEPINFER_PREFILL_OVERLAY=$stage/attention_prefill.py")
fi
[[ "$baseline" == "$root/deepinfer-pr285/single-run."* ]]
test -s "$baseline/aisbench/formal_32768_validated.json"
test -s "$baseline/gpu-memory-utilization.txt"
if [[ -n "$prior" ]]; then
    prior=$(realpath -m -- "$prior")
    [[ "$prior" == "$root/log/deepinfer-forward-mode."*"/diagnostic.exit" || "$prior" == "$root/log/sglang-256k-prefill-delay.exit" || "$prior" == "$root/log/sglang-prefill-delay-allocator."*"/run.exit" ]]
fi

exec {guard_fd}> "$root/log/$queue_lock.lock"
flock -n "$guard_fd"
finish() {
    local status=$?
    printf '%s\n' "$status" >"$stage/candidate.exit.next"
    mv -f -- "$stage/candidate.exit.next" "$stage/candidate.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS+43200))
until [[ -s log/sglang-256k-fuseep-off.exit && -s log/deepinfer-pr285-steady-retest.exit && ( -z "$prior" || -s "$prior" ) ]]; do
    (( SECONDS < deadline )) || exit 75
    sleep 60
done

read -r utilization <"$baseline/gpu-memory-utilization.txt"
bash -n "$stage/run_deepinfer_pr285_single.sh"
python3 - "$stage/run_xllm_aisbench.py" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
compile(p.read_bytes(),str(p),"exec")
PY
source "$root/acquire_910c_node.sh"
while (( SECONDS < deadline )); do
    if timeout --kill-after=3 15 npu-smi info >"$stage/npu-wait.txt.next" 2>/dev/null; then
        mv -f -- "$stage/npu-wait.txt.next" "$stage/npu-wait.txt"
        if task18_910c_node_idle "$stage/npu-wait.txt" 16384; then
            status=0
            env "${candidate_env[@]}" TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=90 \
              DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 \
              TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION="$utilization" TASK18_DEEPINFER_PHASE_SECONDS=5400 \
              TASK18_DEEPINFER_RETRY_PROFILES=32768 TASK18_DEEPINFER_SEED_RUN="$baseline" \
              timeout --kill-after=45 16500 bash "$stage/run_deepinfer_pr285_single.sh" "$model" "$pool" || status=$?
            [[ "$status" == 73 ]] || exit "$status"
        fi
    fi
    sleep 60
done
exit 75
