#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath "$1")
pool=$(realpath "$2")
legacy=$(realpath "$3")
cd "$root"
exec {guard}>peer-profile.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >peer-profile.exit.next; mv -- peer-profile.exit.next peer-profile.exit; }
trap finish EXIT
trap 'exit 143' TERM
test -s peer-profile-preflight.json
sha256sum --check --quiet peer-profile.sha256
deadline=$((SECONDS + 4800))
until [[ -s pull.exit ]]; do
    (( SECONDS < deadline )) || exit 73
    sleep 30
done
test "$(cat pull.exit)" = 0
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
test "$(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image")" = "$image arm64"

diagnostic=$(cat diagnostic.path)
model=$(cat model.path)
export XLLM_RUNTIME_PROFILE=current
export TASK18_XLLM_LOCAL_SMOKE_STAGE="$root" TASK18_XLLM_LOCAL_ACL_BENCH=1
export TASK18_XLLM_ACL_TRIAL_STAGE="$(cat trial.path)"
export TASK18_XLLM_ENGRAM_HASH_STATE="$root/engram/engram_hash_state.bin"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=3600 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS=5400 TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS=5400
export TASK18_XLLM_GROUPED_QLI_RUNTIME="$(cat capsule.path)" TASK18_XLLM_GROUPED_QLI_ARM=auto
export TASK18_XLLM_PAGED_VERIFY_BUCKETS=1 TASK18_XLLM_SHARED_KV_PREFILL=1
timeout --kill-after=40 9600 bash "$diagnostic/run-grouped-profile.sh" "$model" "$pool" "$root/benchmark.lock" 32768
