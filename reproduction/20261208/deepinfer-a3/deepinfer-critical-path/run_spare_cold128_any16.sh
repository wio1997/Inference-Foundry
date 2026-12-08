#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
comparison=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
base="$comparison/arm"
launch="$base/run_cold128_any8.sh"
cd -- "$job"

exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >candidate.exit.next
    mv -f -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$comparison/candidate.exit") == 0 ]]
reference=$(realpath -- "$(cat "$base/active-run.path")")
[[ "$reference" == "$root"/deepinfer-pr285/single-run.* ]]
[[ -z $(docker ps -aq --filter "name=task18-deepinfer285-${reference##*.}") ]]
printf '%s\n' \
    "833cd547cde34ce811ac9245955f1d8e104b1904dab2632dd777500b0088df88  $launch" \
    "cb7801e4d262d269b00924c835037df7416b7975b852975f12675e4e30c177fd  $comparison/cold128-any8-sqlite.json" \
    "76906a43f3dbd6afc47178a9736330ae0a857084bef54dca32b04f156e60e40c  $reference/aisbench/formal_131072_validated.json" \
    "759b6890e6d3ef50ddadd0268c08742790d22345257f8c263f5942482eaeace4  $reference/quality.json" \
    "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285  $base/packed-overlay.sha256" |
    tee reference.sha256 | sha256sum --check --strict
sha256sum --check --strict upload.sha256
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

mkdir arm
find "$base" -maxdepth 1 -type f ! -name active-run.path -print0 |
    xargs -0 cp -p -t arm --
cp -a --reflink=auto -- "$base/packed-source" arm/
grep -qx 'export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1' arm/packed-source/deploy/ascend_910c/performance.env
python3 -B - "$launch" <<'PYLAUNCH' >launcher-contrast.json
from hashlib import sha256
import json
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_bytes()
old = b"    export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=8\n"
new = b"    export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=16\n"
assert source.count(old) == 1 and new not in source
assert source.count(b"--max-num-seqs 4 --max-num-batched-tokens 8192") == 1
candidate = source.replace(old,new)
assert candidate.replace(new,old)==source
Path("arm/run_cold128_any16.sh").write_bytes(candidate)
print(json.dumps({
    "control_launcher_sha256":sha256(source).hexdigest(),
    "candidate_launcher_sha256":sha256(candidate).hexdigest(),
    "only_engine_option":{"DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL":[8,16]},
},indent=2))
PYLAUNCH
bash -n arm/run_cold128_any16.sh

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$reference" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=131072
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=1200 TASK18_DEEPINFER_PHASE_SECONDS=1800
unset TASK18_DEEPINFER_SEED_RUN
printf 'running-cold128-prefill8192-any16\n' >candidate.phase
bash arm/run_cold128_any16.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat arm/active-run.path)")
[[ "$run" == "$root"/deepinfer-pr285/single-run.* ]]
cmp -- "$reference/quality.json" "$run/quality.json"
cp -- "$run/quality.json" "$run/fixed-answer-131072.json"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$job" \
    --reference-tools "$root/aisbench-tools" --profiles 131072 >cold128-any16-sqlite.json
printf 'cold128-any16-formal-and-quality-verified\n' >candidate.phase
