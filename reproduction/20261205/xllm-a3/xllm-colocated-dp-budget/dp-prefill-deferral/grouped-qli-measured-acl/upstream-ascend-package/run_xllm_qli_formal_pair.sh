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
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet preparation.sha256
for helper in prepare_xllm_context.py run_xllm_aisbench.py; do
    if [[ ! -s "$helper" || ! -f "$helper" ]]; then
        printf 'The qualified launcher requires a regular file in its staging directory: %s\n' "$helper" >&2
        exit 66
    fi
done

preceding=$(realpath -- "$(cat preceding-pair.path)")
diag=$(realpath -- "$(cat verified-profile.path)")
[[ "$preceding" == */log/deepinfer-packed-geometry-pair.* && "$diag" == "$root/log/xllm-qli-v3-model-profile."* ]]
test "$(cat "$diag/profile.exit")" = 0
test -s "$diag/native-witness.json"
exec {preceding_guard}<"$preceding/pair.lock"
flock -s -w 54000 "$preceding_guard"
test -s "$preceding/pair.exit"
exec {preceding_guard}<&-

runtime=$(realpath -- "$(cat "$diag/candidate.path")")
[[ "$runtime" == "$root/paged-capsule.qli-v3."* ]]
(cd "$runtime" && sha256sum --check --quiet runtime.sha256)
test -s "$runtime/native-build/task18_xllm_v41_attention.so"
test -s "$runtime/native-build-v3/qli_v3_probe.so"

export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_LOCAL_ACL_BENCH=1 TASK18_XLLM_ACL_TRIAL_STAGE="$(cat "$root/trial.path")"
export TASK18_XLLM_ENGRAM_HASH_STATE="$root/engram/engram_hash_state.bin"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=3600 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS=7200 TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS=18000
export TASK18_XLLM_GROUPED_QLI_ARM=int8 TASK18_XLLM_PAGED_VERIFY_BUCKETS=1 TASK18_XLLM_SHARED_KV_PREFILL=1
export TASK18_XLLM_GROUPED_QLI_RUNTIME="$runtime"

for arm in v2 v3; do
    export TASK18_XLLM_QLI_PROVIDER="$arm"
    printf '%s\n' "$arm" >active-arm
    bash ./run-xllm-formal-provider.sh "$(cat "$root/model.path")" "$pool" "$root/benchmark.lock" 32768 >"$arm.log" 2>&1
    run=$(realpath -- "$(cat "$root/log/active-xllm-grouped-qli-int8.txt")")
    [[ "$run" == "$root/xllm-v41-acl-trial."* ]]
    test -s "$run/aisbench/warmup_32768_validated.json"
    test -s "$run/aisbench/formal_32768_validated.json"
    test -s "$run/grouped-qli-witness.json"
    printf '%s\n' "$run" >"$arm-run.path"
    ionice -c 3 nice -n 15 python3 -B export_xllm_formal_timeline.py "$run" 32768 \
        --reference-tools "$root/aisbench-tools" >"$arm-independent.json.next"
    mv -- "$arm-independent.json.next" "$arm-independent.json"
done
