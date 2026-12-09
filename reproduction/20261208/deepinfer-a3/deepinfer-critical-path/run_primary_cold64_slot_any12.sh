#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
auditor=$(realpath -e -- "$6")
receipt_tools=$(realpath -e -- "$7")
cd -- "$job"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict upload.sha256

[[ $(cat "$control/pair.exit") == 0 ]]
source_arm="$control/arm-1"
bundle="$control/bundle"
previous=$(realpath -e -- "$(cat "$source_arm/active-run.path")")
root=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' \
    "43943a8b6f8efad9d54d7fdb257d3166f82947de6b0ce22ddf5d8433d328e714  $source_arm/launch.sh" \
    "a0695d94dd434943b8773bd15c61553f44b69671fe3ad68f8aa6e6f12c3dd404  $control/arm-1-sqlite.json" \
    "d0fd9f86d9fd92d87e39dbe18951007a44e3241b54248a999e55fd2220223232  $previous/aisbench/formal_65536_validated.json" \
    "3c43d64eae6160bacdcb9ae741832b9861d826da48b2c893eb659c08531dd313  $previous/fixed-answer-65536.json" \
    "d04bc924501e79d3ef833396a97d1ba1fac1abc0e9fbc718f2b836c6d68742db  $bundle/SHA256SUMS" |
    sha256sum --check --strict
(cd -- "$bundle" && sha256sum --check --strict --quiet SHA256SUMS)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd -- "$root" && sha256sum --check --strict --quiet peer-inputs.sha256)
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$previous/container.id")" 2>/dev/null || true) != true ]]

mkdir -- arm
for file in "$source_arm"/*; do
    [[ ${file##*/} == active-run.path ]] || cp -a --reflink=auto -- "$file" arm/
done
(cd -- arm && sha256sum --check --strict --quiet packed-overlay.sha256)
python3 -B - "$source_arm/launch.sh" arm/launch.sh >launch-change.json <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
original = source.read_bytes()
old = b'export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=8\n'
new = b'export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=12\n'
if original.count(old) != 1 or new in original:
    raise ValueError('Expected one pinned ANY vote interval')
candidate = original.replace(old, new)
destination.write_bytes(candidate)
print(json.dumps({'control_launcher_sha256': sha256(original).hexdigest(),
                  'candidate_launcher_sha256': sha256(candidate).hexdigest(),
                  'any_interval_control': 8, 'any_interval_candidate': 12}, indent=2))
PY
bash -n arm/launch.sh

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=65536
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=65536
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_VOTE_BUNDLE="$bundle" TASK18_DEEPINFER_VOTE_MINIMUM=0
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm" TASK18_DEEPINFER_SLOT_VOTE=1
unset TASK18_DEEPINFER_SEED_RUN

printf 'running-cold64-slot-any12\n' >pair.phase
bash arm/launch.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
cmp -- "$previous/fixed-answer-65536.json" "$run/fixed-answer-65536.json"
python3 -B - "$run/prefill-vote-runtime.json" <<'PY'
import json
from pathlib import Path
import sys

observed = json.loads(Path(sys.argv[1]).read_bytes())
expected = dict(sha256='c399830e166b837429d56d0f76cb6b4831bb8ec37205f0d19d8a98113e22b7b3',
                min_ready=0, slot_vote=True, any=12, regular=70)
if observed != expected:
    raise ValueError('Unexpected runtime vote configuration')
PY
cp -- "$run/prefill-vote-runtime.json" candidate-runtime.json
python3 -B "$auditor" "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$root/aisbench-tools" --profiles 65536 >candidate-sqlite.json.next
mv -f -- candidate-sqlite.json.next candidate-sqlite.json
printf 'cold64-slot-any12-qualified\n' >pair.phase
