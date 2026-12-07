#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -- "$1")
baseline=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
[[ "$stage" == "$root/log/deepinfer-256k-http-deadline."* ]]
[[ "$baseline" == "$root/deepinfer-pr285/single-run."* ]]
test -s "$baseline/aisbench/warmup_262144_validated.json"
test ! -s "$baseline/aisbench/formal_262144_validated.json"
test -s "$baseline/gpu-memory-utilization.txt"

exec {guard_fd}>"$root/log/deepinfer-256k-http-retry.lock"
flock -n "$guard_fd"
finish() {
    local status=$?
    printf '%s\n' "$status" >"$stage/retry.exit.next"
    mv -f -- "$stage/retry.exit.next" "$stage/retry.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS+43200))
prior=$(cat "$root/log/active-deepinfer-prefill-normalize-candidate.txt")
[[ "$prior" == "$root/log/deepinfer-prefill-normalize-candidate."* ]]
until [[ -s log/sglang-256k-fuseep-off.exit && -s "$prior/candidate.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    sleep 60
done

read -r utilization <"$baseline/gpu-memory-utilization.txt"
bash -n "$stage/run_deepinfer_pr285_single.sh"
python3 - "$stage" <<'PY'
from pathlib import Path
import sys
for name in ('run_xllm_aisbench.py', 'task18_deepinfer_pr285.py', 'task18_deepinfer_http.py'):
    path=Path(sys.argv[1])/name
    compile(path.read_bytes(),str(path),'exec')
PY
for file in run_deepinfer_pr285_single.sh run_xllm_aisbench.py; do
    install -m 700 "$stage/$file" "$file.next"
    mv -f -- "$file.next" "$file"
done
adapter="$root/deepinfer-pr285/benchmark-adapter"
for file in task18_deepinfer_pr285.py task18_deepinfer_http.py; do
    install -m 644 "$stage/$file" "$adapter/$file.next"
    mv -f -- "$adapter/$file.next" "$adapter/$file"
done

source "$root/acquire_910c_node.sh"
while (( SECONDS < deadline )); do
    if timeout --kill-after=3 15 npu-smi info >"$stage/npu-wait.txt.next" 2>/dev/null; then
        mv -f -- "$stage/npu-wait.txt.next" "$stage/npu-wait.txt"
        if task18_910c_node_idle "$stage/npu-wait.txt" 16384; then
            status=0
            TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=90 \
              DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 \
              TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION="$utilization" TASK18_DEEPINFER_PHASE_SECONDS=5400 \
              TASK18_DEEPINFER_RETRY_PROFILES=262144 TASK18_DEEPINFER_SEED_RUN="$baseline" \
              timeout --kill-after=45 16500 bash "$root/run_deepinfer_pr285_single.sh" "$model" "$pool" || status=$?
            [[ "$status" == 73 ]] || exit "$status"
        fi
    fi
    sleep 60
done
exit 75
