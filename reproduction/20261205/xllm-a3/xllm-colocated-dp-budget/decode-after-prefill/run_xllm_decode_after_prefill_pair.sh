#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$5")
cd "$stage"
exec {guard}>pair.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >pair.exit.next; mv -- pair.exit.next pair.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet preparation.sha256

prior=$(realpath -- "$(cat preceding-campaign.path)")
[[ "$prior" == "$root/log/xllm-formal256-campaign-root."* ]]
exec {prior_guard}<"$prior/timeout-followup.lock"
flock -s -w 64800 "$prior_guard"
test -s "$prior/followup.exit"
exec {prior_guard}<&-

trial=$(realpath -- "$(cat trial.path)")
[[ "$trial" == "$root/log/v41-acl-candidate.repaired."* ]]
export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_LOCAL_ACL_BENCH=1 TASK18_XLLM_ACL_TRIAL_STAGE="$trial"
export TASK18_XLLM_ENGRAM_HASH_STATE="$(cat "$trial/trial-engram-state.path")"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS=10800 TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS=30000
export TASK18_XLLM_DECODE_AFTER_PREFILL
for setting in 0 1; do
    TASK18_XLLM_DECODE_AFTER_PREFILL=$setting
    printf '%s\n' "$setting" >active-arm
    bash ./run_xllm_recovery.sh "$model" "$pool" "$stage/benchmark.lock" 65536 >"arm-$setting.log" 2>&1
    run=$(realpath -- "$(cat "$root/log/active-xllm-v41-acl-trial.txt")")
    [[ "$run" == "$root/xllm-v41-acl-trial."* ]]
    if [[ "$setting" == 1 ]]; then
        grep -qF 'Colocated exclusive Decode opportunity after Prefill' "$run/rank-0.log"
    fi
    test -s "$run/aisbench/formal_65536_validated.json"
    printf '%s\n' "$run" >"arm-$setting.path"
done
