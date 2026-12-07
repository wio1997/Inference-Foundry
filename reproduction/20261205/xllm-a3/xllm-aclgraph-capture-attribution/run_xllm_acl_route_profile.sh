#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
pool=$(realpath -- "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$4")
cd "$stage"
exec {guard}>profile.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >profile.exit.next; mv -- profile.exit.next profile.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet preparation.sha256

pair=$(realpath -- "$(cat preceding-pair.path)")
[[ "$pair" == */log/deepinfer-shared-decode-pair.* ]]
exec {pair_guard}<"$pair/pair.lock"
flock -s -w 135000 "$pair_guard"
test -s "$pair/pair.exit"
exec {pair_guard}<&-

export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_LOCAL_ACL_BENCH=1 TASK18_XLLM_ACL_TRIAL_STAGE="$(cat "$root/trial.path")"
export TASK18_XLLM_ENGRAM_HASH_STATE="$root/engram/engram_hash_state.bin"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=3600 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS=5400 TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS=5400
export TASK18_XLLM_GROUPED_QLI_RUNTIME="$(cat candidate.path)" TASK18_XLLM_GROUPED_QLI_ARM=int8
export TASK18_XLLM_PAGED_VERIFY_BUCKETS=1 TASK18_XLLM_SHARED_KV_PREFILL=1
timeout --kill-after=40 9600 bash ./run-grouped-profile.sh "$(cat "$root/model.path")" \
    "$pool" "$root/benchmark.lock" 32768

run=$(realpath -- "$(cat active-diagnostic.path)")
[[ "$run" == "$root/xllm-v41-acl-trial."* ]]
python3 -B ./verify_qli_v3_model_witness.py "$run" >native-witness.json.next
mv -- native-witness.json.next native-witness.json
python3 -B ./summarize_xllm_acl_routes.py "$run" >route-witness.json.next
mv -- route-witness.json.next route-witness.json
