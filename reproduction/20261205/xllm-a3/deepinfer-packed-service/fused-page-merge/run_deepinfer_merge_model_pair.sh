#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
cd "$stage"
exec {guard}>pair.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >pair.exit.next; mv -- pair.exit.next pair.exit; }
trap finish EXIT
trap 'exit 143' TERM
test "$(cat "$root/log/deepinfer-runtime-preflight.exit")" = 0
sha256sum --check --quiet pair-input.sha256

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200 TASK18_DEEPINFER_PHASE_SECONDS=1800
unset TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_ROUTING_OVERLAY TASK18_DEEPINFER_PREFILL_OVERLAY
unset TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS

for arm in original head-tiles; do
    export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/$arm"
    export DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE=0
    if [[ "$arm" == head-tiles ]]; then DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE=1; fi
    status=0
    timeout --kill-after=50 18000 bash "$stage/$arm/run_deepinfer_pr285_single.sh" "$model" "$pool" formal \
        >"$arm.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$arm.exit"
    run=$(cat "$root/log/active-deepinfer-pr285-single.txt")
    [[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
    printf '%s\n' "$run" >"$arm.path"
    [[ "$status" == 0 ]] || exit "$status"
    python3 - "$run" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1])
for phase, count in (("warmup", 16), ("formal", 32)):
    proof=json.loads((run/"aisbench"/f"{phase}_32768_validated.json").read_bytes())
    assert proof["steady_activity_passed"] and not proof["changed_compile_artifacts"]
    req=proof["request"]
    assert req["exact_actual_inputs_match_shared_dataset"]
    assert (req["input_tokens"], req["successful"], req["output_tokens"], req["max_concurrency"])==(
        32768, count, 1024, 16)
PY
done
