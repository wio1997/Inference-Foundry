#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
probe=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd "$job"
exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >candidate.exit.next
    mv -f -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$probe/probe.exit") == 0 && $(cat "$control/pacing.exit") == 0 ]]
python3 -B - "$probe/probe-records.jsonl" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

raw = Path(sys.argv[1]).read_bytes()
assert sha256(raw).hexdigest() == "2d0aa723ab1811fff44f14429cb66ea93c1547afdcf4bdebc0de8e325447189c"
rows = [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
assert [(r["rows"], r["filtered_fallback"]) for r in rows] == [
    (5, False), (10, False), (20, False), (40, False), (20, True),
]
assert all(r["bitwise_equal"] for r in rows)
PY
[[ -z $(docker ps --filter "name=task18-unfiltered-sampler-${probe##*.}" --format '{{.Names}}') ]]
reference=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
root=${reference%/deepinfer-pr285/*}
[[ "$reference" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' \
    "b69e33835a55c79570b700c3a28a82db9e98c0062040fcbb04665128df15f4fb  $reference/aisbench/formal_131072_validated.json" \
    "3048ef61a9bb6bb5f4b5e15edd8d582afbce138e995e085e97e2630834075273  $control/arm/run_yoco140_alltoall_any8.sh" |
    sha256sum --check --strict --quiet
(cd "$control/arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd "$root" && sha256sum --check --strict --quiet peer-inputs.sha256)

printf 'staging-cold128-unfiltered-verification\n' >candidate.phase
mkdir arm overlay
find "$control/arm" -maxdepth 1 -type f ! -name active-run.path -print0 | xargs -0 cp -p -t arm --
cp -a --reflink=auto -- "$control/arm/packed-source" arm/
layers=arm/packed-source/deepinfer/model_executor/layers
python3 -B prepare_unfiltered_a3_verification.py "$layers" overlay >changed-source-shas.json
sha256sum --check --strict --quiet <<SHA
96bd71fa554d4c52dff72cd548fcf5c5b9b3d5b0be6f01a9f55867daf2c6fd6e  overlay/tilelang_ops/asc910c/fused_sample.py
SHA
cp -a -- overlay/. "$layers/"
(cd arm && sha256sum --check --strict --quiet packed-overlay.sha256)

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$reference" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=131072
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=131072 TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'running-cold128-unfiltered-verification\n' >candidate.phase
bash arm/run_yoco140_alltoall_any8.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' "$run" >run.path
cmp -- "$reference/fixed-answer-131072.json" "$run/fixed-answer-131072.json"
test -s "$run/aisbench/formal_131072_validated.json"
printf 'cold128-unfiltered-verification-collected\n' >candidate.phase
