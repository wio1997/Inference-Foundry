#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
control=$(realpath -- "$2")
packed_manifest=$(realpath -- "$3")
predecessor=$(realpath -- "$4")
deepinfer=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
receipt_tools=$(realpath -- "$9")
profile=${10:-131072}
case "$profile" in
    65536)
        label=cold64
        control_receipt=candidate-native-cold64.json
        control_manifest_sha=d11959e06c3a19d14fc79a1c3144da582d0f4f1d9e7b8bfd4493db5869fb197d
        control_receipt_sha=167f51951b7c702f9db3abcb3f532bed091ab594c857fa0333f3a4da64a35a0b
        control_formal_sha=cfb1c7f3bc29a86e06d1189f733a20ff8738e7be85f3a8e4dd7c1fac33000ded
        control_quality_sha=3c43d64eae6160bacdcb9ae741832b9861d826da48b2c893eb659c08531dd313
        predecessor_kind=trace
        predecessor_label=xllm-cold32-prefill-trace
        ;;
    131072)
        label=cold128
        control_receipt=candidate-native-long.json
        control_manifest_sha=857451047ade93de09917dbc6d98a70df12732ac4575d5eea5a522649db1ea1e
        control_receipt_sha=a245800bae9cee4d0980537281fbea08b7d0f091266a835a2e4a1608c86f7f72
        control_formal_sha=e43d58dc9517f03314dda9764c2426a25d7038b85a115555aae5b6759b300b2e
        control_quality_sha=3624106837d2630fcb3e0d1a6be7eadd49e82af9b343721f8636385c546f5525
        predecessor_kind=queue
        predecessor_label=sglang-cold256
        ;;
    262144)
        label=cold256
        control_receipt=candidate-native-long.json
        control_manifest_sha=857451047ade93de09917dbc6d98a70df12732ac4575d5eea5a522649db1ea1e
        control_receipt_sha=a245800bae9cee4d0980537281fbea08b7d0f091266a835a2e4a1608c86f7f72
        control_formal_sha=7f2f78dc5532a0ed1078008a87da3cdeea00eb3bffce34c0c8cc59d5c644b41c
        control_quality_sha=de95a97ae3dd720967aaa22c0742bfbc99ccaf8433c73fe16df116fd51ea533b
        predecessor_kind=repeat
        predecessor_label=xllm-cold32-eager-cap2048
        ;;
    *) exit 64 ;;
esac
cd -- "$stage"
exec {guard}>pacing.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pacing.exit.next
    mv -f -- pacing.exit.next pacing.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$control/pacing.exit") == 0 && $(cat "$deepinfer/queue.exit") == 0 ]]
printf '%s\n' \
    "$control_manifest_sha  $control/pacing-inputs.sha256" \
    "$control_receipt_sha  $control/$control_receipt" \
    "834e386899cfa77cfbc54c0175281c09adea577b66f89677972e60f0d92e0e08  $packed_manifest" |
    sha256sum --check --strict
(cd -- "$control" && sha256sum --check --strict --quiet pacing-inputs.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$deepinfer/model-controls.sha256")
(cd -- "$deepinfer" && sha256sum --check --strict --quiet peer-inputs.sha256)
(cd -- "$control/arm/packed-source" && sha256sum --check --strict --quiet "$packed_manifest")

mkdir arm
while read -r _ rel; do
    cp -p -- "$control/$rel" "$rel"
done <"$control/pacing-inputs.sha256"
cp -p -- "$control/pacing-inputs.sha256" .
sha256sum --check --strict --quiet pacing-inputs.sha256
cp -a --reflink=auto -- "$control/arm/packed-source" arm/
(cd -- arm/packed-source && sha256sum --check --strict --quiet "$packed_manifest")
if [[ "$profile" != 131072 ]]; then
    sha256sum --check --strict --quiet upload.sha256
    cp -p -- seed_physical_ca.py arm/seed_physical_ca.py
fi

previous=$(realpath -- "$(cat "$control/arm/active-run.path")")
[[ "$previous" == "$deepinfer"/deepinfer-pr285/single-run.* ]]
printf '%s\n' \
    "a1f081358020dd9af0d42d27c2a8f5324a7dba68796012819c30566300e00377  $previous/aisbench/measurement_scope.json" \
    "$control_formal_sha  $previous/aisbench/formal_${profile}_validated.json" \
    "$control_quality_sha  $previous/fixed-answer-$profile.json" |
    sha256sum --check --strict
[[ -d "$previous/triton" && -s "$previous/container.id" ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$previous/container.id")" 2>/dev/null || true) != true ]]

candidate=arm/run_yoco140_alltoall_any8.sh
python3 -B - arm/run_yoco140_alltoall_any4.sh "$candidate" >launch-change.json <<'PYCODE'
from hashlib import sha256
import json
from pathlib import Path
import sys

source, output = map(Path, sys.argv[1:])
original = source.read_bytes()
key = b"DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL"
old, new = b"export " + key + b"=4", b"export " + key + b"=8"
assert original.count(old) == 1 and new not in original
assert original.count(b"--max-num-batched-tokens 8192") == 1
candidate = original.replace(old, new)
assert candidate.replace(new, old) == original
with output.open("xb") as stream:
    stream.write(candidate)
print(json.dumps({
    "control_launcher_sha256": sha256(original).hexdigest(),
    "candidate_launcher_sha256": sha256(candidate).hexdigest(),
    "only_engine_option": {"name": key.decode(), "control": 4, "candidate": 8},
    "max_num_batched_tokens": 8192,
    "seed_helper": "physical-CA helper using the completed same-host qualified ANY4 cache",
}, indent=2))
PYCODE
bash -n "$candidate"

printf 'waiting-for-primary-%s-terminal\n' "$predecessor_label" >pacing.phase
pid=$(cat "$predecessor/$predecessor_kind.pid")
predecessor_exit="$predecessor/$predecessor_kind.exit"
deadline=$((SECONDS + 36000))
until [[ -s "$predecessor_exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor_exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
# A failed predecessor needs inspection before reusing the shared devices.
[[ $(cat "$predecessor_exit") == 0 ]] || exit 77

export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE="$profile"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES="$profile"
export TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-primary-%s-any8\n' "$label" >pacing.phase
bash "$candidate" "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat arm/active-run.path)")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
grep -F 'max_num_batched_tokens=8192' "$run/engine.log" >/dev/null
cmp -- "$previous/fixed-answer-$profile.json" "$run/fixed-answer-$profile.json"
test -s "$run/physical-ca-compile-seed.json"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$deepinfer/aisbench-tools" --profiles "$profile" >"candidate-native-$label.json.next"
mv -f -- "candidate-native-$label.json.next" "candidate-native-$label.json"
printf 'primary-%s-any8-formal-and-quality-verified\n' "$label" >pacing.phase
