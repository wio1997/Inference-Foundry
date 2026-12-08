#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
reference=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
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

[[ $(cat "$reference/pair.exit") == 0 ]]
base="$reference/arm-8192"
previous=$(realpath -- "$(cat "$base/active-run.path")")
[[ "$previous" == "$root"/deepinfer-pr285/single-run.* ]]
[[ -z $(docker ps -aq --filter "name=task18-deepinfer285-${previous##*.}") ]]
printf '%s\n' \
    "bbbc6821f360be61c7dc4dd4f2cf0a998f605aa9062d836b8045a00e7d404853  $base/launch.sh" \
    "ec785a082d1fd99f9f04bb15eb2d1399fd3a023ec351c94577b0fd2a9494422f  $reference/arm-8192-sqlite.json" \
    "5df3f346f520f91876033daa4115d2b5c8e02297bb7fb4e97063a0d38632a63f  $previous/aisbench/measurement_scope.json" |
    tee reference.sha256 | sha256sum --check --strict
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd -- "$base" && sha256sum --check --strict --quiet "$reference/overlay-files.sha256")
(cd -- "$base/packed-source" && sha256sum --check --strict --quiet "$reference/packed-source.sha256")
sha256sum --check --strict upload.sha256

mkdir arm
while read -r _ file; do
    cp -p -- "$base/$file" arm/
done <"$reference/overlay-files.sha256"
cp -a --reflink=auto -- "$base/packed-source" arm/
cp -p -- "$base/seed_deepinfer_triton_cache.py" arm/
(cd -- arm && sha256sum --check --strict --quiet "$reference/overlay-files.sha256")
(cd -- arm/packed-source && sha256sum --check --strict --quiet "$reference/packed-source.sha256")
python3 -B - "$base/launch.sh" <<'PY' >launcher-contrast.json
from hashlib import sha256
import json
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_bytes()
old = b"export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=4"
new = b"export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=8"
assert source.count(old) == 1 and new not in source
assert source.count(b"--max-num-batched-tokens 8192") == 1
updated = source.replace(old, new)
Path("arm/launch.sh").write_bytes(updated)
print(json.dumps({"reference_sha256": sha256(source).hexdigest(),
                  "candidate_sha256": sha256(updated).hexdigest(),
                  "only_option": ["DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL", 4, 8]}, indent=2))
PY
bash -n arm/launch.sh

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$root/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=1200 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_SEED_RUN="$previous" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
printf 'running-cold32-any8-prefill8192\n' >candidate.phase
bash arm/launch.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat arm/active-run.path)")
[[ "$run" == "$root"/deepinfer-pr285/single-run.* ]]
cmp "$previous/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$job" \
    --reference-tools "$root/aisbench-tools" --profiles 32768 >cold32-any8-sqlite.json
printf 'cold32-any8-formal-and-quality-verified\n' >candidate.phase
