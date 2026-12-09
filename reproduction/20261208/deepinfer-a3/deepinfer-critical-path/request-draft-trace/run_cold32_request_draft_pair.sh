#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
selected=$(realpath -e -- "$2")
vote_pair=$(realpath -e -- "$3")
bundle=$(realpath -e -- "$4")
preceding=$(realpath -e -- "$5")
model=$(realpath -e -- "$6")
pool=$(realpath -e -- "$7")
legacy=$(realpath -e -- "$8")
cd -- "$job"
exec {lock}>pair.lock
flock -n "$lock"
[[ ! -e pair.exit && $(cat prepare.exit) == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-fusion-scoped-rotated-128k\n' >pair.phase
pid=$(cat "$preceding/run.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/run.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/run.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/run.exit") == 0 ]] || exit 77

(cd -- "$bundle" && sha256sum --check --strict --quiet SHA256SUMS)
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=32768
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_VOTE_BUNDLE="$bundle" TASK18_DEEPINFER_VOTE_MINIMUM=0 TASK18_DEEPINFER_SLOT_VOTE=0
unset TASK18_DEEPINFER_SEED_RUN

for mode in selected vote-off; do
    if [[ "$mode" == selected ]]; then
        previous=$(realpath -e -- "$(cat "$selected/arm/active-run.path")")
    else
        previous=$(realpath -e -- "$(cat "$vote_pair/arm-0/active-run.path")")
    fi
    root=${previous%/deepinfer-pr285/*}
    [[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
    stage="$job/$mode"
    [[ ! -e "$stage/active-run.path" ]]
    (cd -- "$stage" && sha256sum --check --strict --quiet instrumented-launch.sha256)
    (cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
    printf 'running-cold32-request-drafts-%s\n' "$mode" >pair.phase
    TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage" \
        TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" \
        bash "$stage/launch.sh" "$model" "$pool" formal >"$mode.log" 2>&1
    run=$(realpath -e -- "$(cat "$stage/active-run.path")")
    [[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
    cmp -- "$previous/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
    python3 -B extract_formal_draft_trace_rank_identity.py "$run" --profile 32768 >"$mode-draft-counters.json"
done
printf 'cold32-request-draft-pair-complete\n' >pair.phase
