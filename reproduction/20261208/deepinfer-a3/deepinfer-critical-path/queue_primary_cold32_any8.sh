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
seed_helper=$(realpath -- "${10}")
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
    "857451047ade93de09917dbc6d98a70df12732ac4575d5eea5a522649db1ea1e  $control/pacing-inputs.sha256" \
    "c1c54944052b76b2c3086ff33f641ba2c5bfba07e751a61346c124b4783d648a  $control/candidate-native-cold32.json" \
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

previous=$(realpath -- "$(cat "$control/arm/active-run.path")")
[[ "$previous" == "$deepinfer"/deepinfer-pr285/single-run.* ]]
printf '%s\n' \
    "a1f081358020dd9af0d42d27c2a8f5324a7dba68796012819c30566300e00377  $previous/aisbench/measurement_scope.json" \
    | sha256sum --check --strict
[[ -d "$previous/triton" && -s "$previous/container.id" ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$previous/container.id")" 2>/dev/null || true) != true ]]
cp -p -- "$seed_helper" arm/seed_deepinfer_triton_cache.py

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
old_seed = b'"$root/seed_deepinfer_triton_cache.py"'
new_seed = b'"$launcher_dir/seed_deepinfer_triton_cache.py"'
assert original.count(old_seed) == 1 and new_seed not in original
candidate = original.replace(old, new).replace(old_seed, new_seed)
assert candidate.replace(new, old).replace(new_seed, old_seed) == original
with output.open("xb") as stream:
    stream.write(candidate)
print(json.dumps({
    "control_launcher_sha256": sha256(original).hexdigest(),
    "candidate_launcher_sha256": sha256(candidate).hexdigest(),
    "only_engine_option": {"name": key.decode(), "control": 4, "candidate": 8},
    "max_num_batched_tokens": 8192,
    "seed_helper": "stage-local, seeded from the completed same-host ANY4 run",
}, indent=2))
PYCODE
bash -n "$candidate"

printf 'waiting-for-primary-sglang-short-terminal\n' >pacing.phase
pid=$(cat "$predecessor/queue.pid")
predecessor_exit="$predecessor/queue.exit"
deadline=$((SECONDS + 14400))
until [[ -s "$predecessor_exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor_exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
# A failed predecessor needs inspection before reusing the shared devices.
[[ $(cat "$predecessor_exit") == 0 ]] || exit 77

export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$deepinfer/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_SEED_RUN="$previous"
printf 'starting-primary-cold32-any8\n' >pacing.phase
bash "$candidate" "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat arm/active-run.path)")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
grep -F 'max_num_batched_tokens=8192' "$run/engine.log" >/dev/null
cmp -- "$previous/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
test -s "$run/triton-seed.json"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$deepinfer/aisbench-tools" --profiles 32768 >candidate-native-cold32.json.next
mv -f -- candidate-native-cold32.json.next candidate-native-cold32.json
printf 'primary-cold32-any8-formal-and-quality-verified\n' >pacing.phase
