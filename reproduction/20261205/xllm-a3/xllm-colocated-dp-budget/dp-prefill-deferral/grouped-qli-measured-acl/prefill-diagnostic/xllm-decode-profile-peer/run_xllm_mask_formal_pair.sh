#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
pool=$(realpath -- "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$4")
cd "$stage"
exec {guard}>pair.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >pair.exit.next; mv -- pair.exit.next pair.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet preparation.sha256

if [[ -s preceding-pair.path ]]; then
    prior=$(realpath -- "$(cat preceding-pair.path)")
    profile=$(realpath -- "$(cat preceding-profile.path)")
    [[ "$prior" == "$root/log/xllm-mask-formal-pair."* && "$profile" == "$root/log/xllm-qli-v3-model-profile."* ]]
    exec {prior_guard}<"$prior/pair.lock"
    flock -s -w 36000 "$prior_guard"
    previous_status=$(cat "$prior/pair.exit")
    exec {prior_guard}<&-
    if [[ "$previous_status" == 0 ]]; then
        printf '%s\n' 'The preceding pair already qualified.' >retry-status.txt
        exit 0
    fi
    python3 - "$(cat compile-affected-warmup.path)" <<'PY'
import json
from pathlib import Path
import sys

receipt = json.loads(Path(sys.argv[1]).read_bytes())
assert not receipt['steady_activity_passed'] and receipt['changed_compile_artifacts']
assert receipt['request']['phase'] == 'warmup' and receipt['request']['input_tokens'] == 32768
assert receipt['xllm_counters']['zero_prefix_hits_with_expected_admissions']
PY
    exec {profile_guard}<"$profile/profile.lock"
    flock -s -w 18000 "$profile_guard"
    test -s "$profile/profile.exit"
    exec {profile_guard}<&-
fi

original=$(realpath -- "$(cat original-runtime.path)")
candidate=$(realpath -- "$(cat candidate-runtime.path)")
[[ "$original" == "$root/paged-capsule."* && "$candidate" == "$root/paged-capsule.mask-broadcast."* ]]
cmp -- "$original/run-xllm-grouped-recovery.sh" "$candidate/run-xllm-grouped-recovery.sh"
cmp -- "$original/grouped-launch.sh" "$candidate/grouped-launch.sh"
for runtime in "$original" "$candidate"; do
    (cd "$runtime" && sha256sum --check --quiet runtime.sha256)
done

export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_LOCAL_ACL_BENCH=1 TASK18_XLLM_ACL_TRIAL_STAGE="$(cat "$root/trial.path")"
export TASK18_XLLM_ENGRAM_HASH_STATE="$root/engram/engram_hash_state.bin"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=3600 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS=7200 TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS=18000
export TASK18_XLLM_GROUPED_QLI_ARM=auto TASK18_XLLM_PAGED_VERIFY_BUCKETS=1 TASK18_XLLM_SHARED_KV_PREFILL=1
for arm in original candidate; do
    if [[ "$arm" == original ]]; then runtime=$original; else runtime=$candidate; fi
    export TASK18_XLLM_GROUPED_QLI_RUNTIME="$runtime"
    printf '%s\n' "$arm" >active-arm
    launcher="$runtime/run-xllm-grouped-recovery.sh"
    if [[ -f run-xllm-qualification.sh ]]; then launcher="$stage/run-xllm-qualification.sh"; fi
    bash "$launcher" "$(cat "$root/model.path")" "$pool" "$root/benchmark.lock" \
        32768 >"$arm.log" 2>&1
    run=$(realpath -- "$(cat "$root/log/active-xllm-grouped-qli-auto.txt")")
    [[ "$run" == "$root/xllm-v41-acl-trial."* ]]
    test -s "$run/aisbench/formal_32768_validated.json"
    test -s "$run/grouped-qli-witness.json"
    printf '%s\n' "$run" >"$arm-run.path"
done
