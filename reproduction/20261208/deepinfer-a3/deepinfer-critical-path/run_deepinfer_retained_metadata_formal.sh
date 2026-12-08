#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
reference=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$6")
[[ "$stage" == "$root/log/"* && $(cat "$root/quality.exit") == 0 ]]
cd "$stage"
exec {guard}>formal.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >formal.exit.next
    mv -- formal.exit.next formal.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
cmp -- seed_retained_metadata_quality.py "$root/seed_retained_metadata_quality.py"
printf 'waiting-vllm-reference\n' >formal.phase
deadline=$((SECONDS + 14400))
pid=$(cat "$reference/sequence.pid")
until [[ -s "$reference/reference.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$reference/reference.exit") == 0 ]]
quality=$(realpath -- "$(cat "$root/quality.run")")
[[ "$quality" == "$root/deepinfer-pr285/single-run."* && -s "$quality/container.id" ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$quality/container.id")" 2>/dev/null || true) != true ]]
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
nice -n 18 ionice -c 3 python3 -B prepare_retained_metadata_formal.py "$root" \
    "$reference/foundry-runs/spec4/runtime" "$quality" >preflight.json
bash -n "$root/candidate/run_retained_formal.sh"

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$root/candidate"
export TASK18_DEEPINFER_QUALITY_SOURCE="$quality"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200
export TASK18_DEEPINFER_RETRY_PROFILES=131072 TASK18_DEEPINFER_PHASE_SECONDS=1800
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-cold128\n' >formal.phase
bash "$root/candidate/run_retained_formal.sh" "$model" "$pool" formal >candidate.log 2>&1
