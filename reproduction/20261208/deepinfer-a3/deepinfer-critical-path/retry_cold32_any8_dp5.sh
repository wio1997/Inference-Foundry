#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
reference=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
manifest_root=$(realpath -- "$7")
first_trial=$(realpath -- "$8")
base="$reference/arm"
qualified="$reference/cold32-any8-sqlite.json"
expected_launcher=efa10b9fbb35c767783b6d2cc6748cda4f879dbaa5dce98de2c606ecca3dee79
expected_receipt=eb4bf90f836bb38009858b19fa8e277f3a8a1997e8f87d5047eef43f3b630811
[[ $(cat "$reference/candidate.exit") == 0 && $(cat "$manifest_root/pair.exit") == 0 ]]
cd -- "$job"
exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >candidate.exit.next
    mv -f -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

previous=$(realpath -- "$(cat "$base/active-run.path")")
[[ "$previous" == "$root"/deepinfer-pr285/single-run.* ]]
[[ -z $(docker ps -aq --filter "name=task18-deepinfer285-${previous##*.}") ]]
printf '%s\n' \
    "$expected_launcher  $base/launch.sh" \
    "$expected_receipt  $qualified" \
    "5df3f346f520f91876033daa4115d2b5c8e02297bb7fb4e97063a0d38632a63f  $previous/aisbench/measurement_scope.json" |
    tee reference.sha256 | sha256sum --check --strict
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd -- "$base" && sha256sum --check --strict --quiet "$manifest_root/overlay-files.sha256")
(cd -- "$base/packed-source" && sha256sum --check --strict --quiet "$manifest_root/packed-source.sha256")
sha256sum --check --strict upload.sha256

mkdir arm
while read -r _ file; do
    cp -p -- "$base/$file" arm/
done <"$manifest_root/overlay-files.sha256"
cp -a --reflink=auto -- "$base/packed-source" arm/
cp -p -- "$base/seed_deepinfer_triton_cache.py" arm/
(cd -- arm && sha256sum --check --strict --quiet "$manifest_root/overlay-files.sha256")
(cd -- arm/packed-source && sha256sum --check --strict --quiet "$manifest_root/packed-source.sha256")
python3 -B - "$base/launch.sh" <<'PYLAUNCH' >launcher-contrast.json
from hashlib import sha256
import json
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_bytes()
original = b"--max-num-seqs 4"
replacement = b"--max-num-seqs 5"
assert source.count(original) == 1 and replacement not in source
assert source.count(b"--max-num-batched-tokens 8192") == 1
assert source.count(b"export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=8") == 1
updated = source.replace(original, replacement)
assert updated.replace(replacement, original) == source
Path("arm/launch.sh").write_bytes(updated)
print(json.dumps({"reference_sha256": sha256(source).hexdigest(),
                  "candidate_sha256": sha256(updated).hexdigest(),
                  "only_option": ["--max-num-seqs", 4, 5],
                  "client_concurrency": 16, "prefill_any_interval": 8, "prefill_tokens": 8192}, indent=2))
PYLAUNCH
bash -n arm/launch.sh

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$root/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=1200 TASK18_DEEPINFER_PHASE_SECONDS=1800
printf 'waiting-for-prior-dp5-terminal\n' >candidate.phase
pid=$(cat "$first_trial/candidate.pid")
deadline=$((SECONDS + 2400))
until [[ -s "$first_trial/candidate.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$first_trial/candidate.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$first_trial/candidate.exit") == 1 ]]
seed_run=$(realpath -- "$(cat "$first_trial/arm/active-run.path")")
[[ "$seed_run" == "$root"/deepinfer-pr285/single-run.* ]]
printf '%s\n' \
    "f2da21f659f9d3e07066e75910b1885b3d76bc51d8fadc7440211a5b0d8e4859  $first_trial/arm/launch.sh" \
    "fdb972cb71ef1a248b6eefdca496eb22a947c5a121af51db0e5d60836e9a0536  $seed_run/aisbench/warmup_32768_validated.json" \
    "daf4f53bf28bf992c8acd6be71cbde85303ddd562001c9e0aaeb6d14b78d11b4  $seed_run/aisbench/formal_32768_validated.json" |
    tee same-option-seed.sha256 | sha256sum --check --strict
cmp -- "$first_trial/arm/launch.sh" arm/launch.sh
cmp -- "$previous/fixed-answer-32768.json" "$seed_run/fixed-answer-32768.json"
[[ -z $(docker ps -aq --filter "name=task18-deepinfer285-${seed_run##*.}") ]]
export TASK18_DEEPINFER_SEED_RUN="$seed_run" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
printf 'running-cold32-any8-dp5-same-option-cache\n' >candidate.phase
bash arm/launch.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat arm/active-run.path)")
[[ "$run" == "$root"/deepinfer-pr285/single-run.* ]]
grep -Fq 'max_num_seqs=5' "$run/engine.log"
cmp "$previous/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$job" \
    --reference-tools "$root/aisbench-tools" --profiles 32768 >cold32-any8-dp5-sqlite.json
printf 'cold32-any8-dp5-formal-and-quality-verified\n' >candidate.phase
