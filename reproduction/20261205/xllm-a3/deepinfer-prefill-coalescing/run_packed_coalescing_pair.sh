#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
candidate=$(realpath -- "$2")
seed=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$stage"
[[ "$stage" == "$root"/log/deepinfer-packed-coalescing.* ]]
[[ "$candidate" == "$root"/log/deepinfer-prefill-coalescing-runtime.* ]]
[[ "$seed" == "$root"/deepinfer-pr285/single-run.* ]]
[[ $(cat preflight.exit) == 0 ]]
sha256sum --check --quiet SHA256SUMS packed-overlay.sha256

exec {guard}>"$root/log/deepinfer-packed-coalescing.lock"
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage" TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0
export TASK18_DEEPINFER_PREFILL_COALESCE_BUNDLE="$candidate"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_SEED_RUN="$seed" TASK18_DEEPINFER_RETRY_PROFILES=65536
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION
read -r TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION <"$seed/gpu-memory-utilization.txt"
unset TASK18_DEEPINFER_ROUTING_OVERLAY TASK18_DEEPINFER_PREFILL_OVERLAY
unset TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS

for polls in 0 4; do
    export TASK18_DEEPINFER_PREFILL_COALESCE_POLLS="$polls"
    status=0
    timeout --kill-after=50 9000 bash run_deepinfer_pr285_single.sh "$model" "$pool" formal \
        >"arm-$polls.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"arm-$polls.exit"
    [[ "$status" == 0 ]] || exit "$status"
    run=$(cat "arm-$polls.path")
    [[ "$run" == "$root"/deepinfer-pr285/single-run.* && "$run" != "$seed" ]]
    python3 - "$run" "$polls" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
launch = json.loads((run / "prefill-coalescing-runtime.json").read_bytes())
assert launch["prefill_coalesce_polls"] == int(sys.argv[2])
assert launch["prefill_any_attempt_interval"] == 1
assert launch["sha256"] == "cee7cc4f1d03e8fdf8f8583d4a264a7ed6422456bfe7e99b8192b360987fdc33"
formal = json.loads((run / "aisbench/formal_65536_validated.json").read_bytes())
assert formal["steady_activity_passed"] and not formal["changed_compile_artifacts"]
request = formal["request"]
assert request["exact_actual_inputs_match_shared_dataset"]
assert (request["input_tokens"], request["successful"], request["output_tokens"],
        request["max_concurrency"]) == (65536, 32, 1024, 16)
PY
done
