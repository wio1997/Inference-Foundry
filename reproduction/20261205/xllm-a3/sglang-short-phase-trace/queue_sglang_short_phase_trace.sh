#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
prior=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
[[ "$stage" == "$root"/log/sglang-qli-geometry.short-trace.* ]]
[[ "$prior" == "$root"/log/sglang-decode-before-prefill.* ]]
cd -- "$stage"
sha256sum --check --quiet SHA256SUMS
test "$(cat short-trace-preflight.exit)" = 0
runtime=$(cat runtime.path)
tools=$(cat tools.path)
preflight=$(cat preflight-32768.path)
[[ "$runtime" == "$root"/sglang-diagnostic-inputs/two-donor-runtime.* ]]
[[ "$tools" == "$root"/sglang-diagnostic-inputs/following-batch-tools.* ]]
[[ "$preflight" == "$runtime"/mixed-trace.* && -s "$preflight/dataset-preflight.json" ]]
printf '%s  %s\n' \
    a58e774144e837fcf93a10b12b6578c10c41696c23cf0964b937e2487e7b0d18 "$tools/sglang_scheduler_trace.py" \
    f6d8f9105d002c662a3eed8f06f9d127cc7fb2ebf02b4178277a34ea8e5302f7 "$tools/scheduler.py" \
    | sha256sum --check --quiet
exec {guard}>"$root/log/sglang-short-phase-trace.lock"
flock -n "$guard"

finish() {
    local status=$?
    printf '%s\n' "$status" >short-trace.exit.next
    mv -f -- short-trace.exit.next short-trace.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS+72000))
until [[ -s "$prior/publish.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    read -r pid <"$prior/publish.pid"
    [[ "$pid" =~ ^[0-9]+$ ]]
    if ! ps -p "$pid" -o pid= >/dev/null; then
        [[ -s "$prior/publish.exit" ]] || exit 76
        break
    fi
    sleep 45
done

export TASK18_SGLANG_TRACE_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_SGLANG_TRACE_DEVICE_WAIT_SECONDS=14400
unset TASK18_SGLANG_TRACE_DRY_RUN TASK18_SGLANG_PREFILL_PROFILE_STEP TASK18_SGLANG_DP_SPEC_PREFILL_COORDINATION
unset TASK18_SGLANG_DP_ENGRAM_OVERLAY TASK18_SGLANG_DP_SPARSE_OVERLAY TASK18_SGLANG_QLI_WORK_OVERLAY TASK18_SGLANG_QLI_VIRTUAL_OVERLAY
timeout --kill-after=60 19600 bash ./run_sglang_mixed_trace.sh "$runtime" "$pool" "$tools" 32768 isolated
out=$(cat artifact.path)
[[ "$out" == "$runtime"/mixed-trace.* && "$out" != "$preflight" ]]
python3 ./summarize_sglang_mixed_trace.py "$out" --input-tokens 32768 \
    --dataset-sha256 2ae5083c0b0ca50b98a0d8976c6d8ec8a370d92e475061a1f05584688b9776f1 >short-trace-analysis.json.next
mv -f -- short-trace-analysis.json.next short-trace-analysis.json
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("short-trace-analysis.json").read_text())
cohorts = report["decode_result_wait_by_following_mode"]
assert any(row["following_mode"] != "no_following_submission_observed" for row in cohorts)
assert any(row.get("copy_status_before_following") for row in cohorts)
PY
