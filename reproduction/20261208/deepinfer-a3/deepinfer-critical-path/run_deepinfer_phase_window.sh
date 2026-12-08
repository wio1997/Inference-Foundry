#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
baseline=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
preceding=$(realpath -- "$7")
cd "$stage"
exec {guard}>trace.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trace.exit.next
    mv -- trace.exit.next trace.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
test "$(cat "$baseline/original.exit")" = 0

printf 'waiting-cold64\n' >trace.phase
pid=$(cat "$preceding/relay.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/tier.exit" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
        break
    fi
    ((SECONDS < deadline)) || exit 75
    sleep 15
done

python3 -B prepare_phase_window.py "$baseline/original" "$stage/diagnostic" >preflight.json
bash -n diagnostic/run_deepinfer_pr285_single.sh
(cd diagnostic && sha256sum --check --strict --quiet packed-overlay.sha256)

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200
export DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE=0
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/diagnostic"
unset TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_ROUTING_OVERLAY TASK18_DEEPINFER_PREFILL_OVERLAY
unset TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS TASK18_DEEPINFER_RETRY_PROFILES

printf 'starting-isolated-diagnostic\n' >trace.phase
timeout --kill-after=50 7800 bash diagnostic/run_deepinfer_pr285_single.sh "$model" "$pool" smoke >diagnostic.log 2>&1
run=$(realpath -- "$(cat diagnostic/diagnostic.run)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* && -s "$run/phase-trace-receipt.json" ]]
cp "$run/phase-trace-receipt.json" trace-receipt.json
