#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
original=$(realpath -- "$2")
candidate=$(realpath -- "$3")
handoff=$(realpath -- "$4")
references=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$stage"
[[ "$stage" == "$root"/log/xllm-formal-long-phase-recovery.* ]]
[[ "$original" == "$root"/xllm-v41-acl-trial.* && "$candidate" == "$root"/log/v41-acl-candidate.repaired.* ]]
[[ "$handoff" == "$root"/log/xllm-reference-terminal-gate.verified-owners.* ]]
[[ "$references" == "$root"/log/matched-four-framework-primary.* ]]
[[ "$(cat preflight.exit)" == 0 ]]
sha256sum --check --quiet SHA256SUMS
finish() {
    local rc=$?
    printf '%s\n' "$rc" >recovery.exit.next
    mv -f -- recovery.exit.next recovery.exit
}
trap finish EXIT
trap 'exit 143' TERM
exec {queue_fd}>"$root/log/xllm-formal-missing-tiers.lock"
flock -n "$queue_fd"
deadline=$((SECONDS + 46800))
wait_for_receipt() {
    local receipt=$1
    until [[ -s "$receipt" ]]; do
        (( SECONDS < deadline )) || exit 75
        sleep 60
    done
}
wait_for_receipt "$candidate/trial-driver/trial.exit"
phase_seconds=10800
campaign_seconds=43200
python3 plan_xllm_formal_recovery.py "$original" --parent-terminal \
    --phase-seconds "$phase_seconds" --campaign-seconds "$campaign_seconds" >final-recovery-plan.json
python3 -c 'import json; p=json.load(open("final-recovery-plan.json")); print("\n".join(str(t["input_tokens"]) for t in p["tiers"] if t["state"]=="missing"))' \
    >missing-tiers.txt
mapfile -t missing <missing-tiers.txt
(( ${#missing[@]} )) || exit 0

# The reference suite gets the first handover of the shared node. Failed
# reference attempts still release the node and leave evidence to inspect.
wait_for_receipt "$handoff/handoff.exit"
[[ "$(cat "$handoff/handoff.exit")" == 0 ]]
wait_for_receipt "$root/log/vllm-peer-reference-after-xllm.exit"
wait_for_receipt "$references/same-host-follow.exit"
printf 'vllm=%s\nfollowers=%s\n' \
    "$(cat "$root/log/vllm-peer-reference-after-xllm.exit")" \
    "$(cat "$references/same-host-follow.exit")" >reference-terminal-status.txt

exec {suite_fd}>"$root/log/xllm-v41-eager-trial.queue.lock"
flock -w 120 "$suite_fd"
read -r expected_engine <"$candidate/engine.sha256"
[[ "$expected_engine" == 9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc ]]
hash_state=$(cat "$candidate/trial-engram-state.path")
[[ "$hash_state" == "$candidate/engram-state."*"/engram_hash_state.bin" && -s "$hash_state" ]]
export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_LOCAL_ACL_BENCH=1 TASK18_XLLM_ACL_TRIAL_STAGE="$candidate"
export TASK18_XLLM_ENGRAM_HASH_STATE="$hash_state" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=14400 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS="$phase_seconds" TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS="$campaign_seconds"
bash "$stage/run_xllm_recovery.sh" "$model" "$pool" "$stage/benchmark.lock" "${missing[@]}"
result=$(cat "$root/log/active-xllm-v41-acl-trial.txt")
[[ "$result" == "$root"/xllm-v41-acl-trial.* && "$result" != "$original" ]]
printf '%s\n' "$result" >recovery-run.path
