#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
predecessor=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
base="$control/arm"
cd -- "$job"
exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local result=$?
    printf '%s\n' "$result" >candidate.exit.next
    mv -f -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
[[ $(cat "$predecessor/pair.exit") == 0 && $(cat "$control/candidate.exit") == 0 ]]
source_run=$(realpath -e -- "$(cat "$base/active-run.path")")
root=$(dirname -- "$(dirname -- "$source_run")")
[[ "$source_run" == "$root"/deepinfer-pr285/single-run.* ]]
[[ -z $(docker ps -aq --filter "name=^/task18-deepinfer285-${source_run##*.}$") ]]
launcher="$base/run_cold256_any8.sh"
printf '%s\n' \
    "359b53230cb63f5f9d068d7a204c77114f50b63d4402027cd8271d15981e880d  $launcher" \
    "f16147cc1633a6e2f6939964aaceaa144f1417a08455ad854e6f488609107f67  $control/cold256-any8-sqlite.json" \
    "e3320f2bf97e2e80d4d69aea230104491088c17af99a92ebfec2cec58d153300  $source_run/quality.json" |
    tee reference.sha256 | sha256sum --check --strict
(cd -- "$base" && sha256sum --check --strict --quiet packed-overlay.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
physical_formal=$(awk '$1=="76906a43f3dbd6afc47178a9736330ae0a857084bef54dca32b04f156e60e40c" && $2 ~ /\/formal_131072_validated\.json$/ {print $2}' "$control/reference.sha256")
physical_formal=$(realpath -e -- "$physical_formal")
physical_seed=$(dirname -- "$(dirname -- "$physical_formal")")
[[ "$physical_seed" == "$root"/deepinfer-pr285/single-run.* ]]
printf '%s  %s\n' 76906a43f3dbd6afc47178a9736330ae0a857084bef54dca32b04f156e60e40c "$physical_formal" |
    sha256sum --check --strict

mkdir arm
find "$base" -maxdepth 1 -type f ! -name active-run.path -print0 |
    xargs -0 cp -p -t arm --
cp -a --reflink=auto -- "$base/packed-source" arm/
python3 -B - "$launcher" <<'PY' >launcher-contrast.json
from hashlib import sha256
import json
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_bytes()
before = b"--max-num-batched-tokens 8192 "
after = b"--max-num-batched-tokens 12288 "
if (source.count(before) != 1 or
        source.count(b"export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=8") != 1 or
        source.count(b"packed-yoco140 --input-tokens 262144") != 1):
    raise ValueError("Unexpected launch contract")
candidate = source.replace(before, after, 1)
Path("arm/launch.sh").write_bytes(candidate)
print(json.dumps({
    "control_launcher_sha256": sha256(source).hexdigest(),
    "candidate_launcher_sha256": sha256(candidate).hexdigest(),
    "fixed_any_interval": 8,
    "formal_input_tokens": 262144,
    "only_launch_change": ["--max-num-batched-tokens", 8192, 12288],
}, indent=2))
PY
bash -n arm/launch.sh

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$physical_seed" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=262144
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=1200 TASK18_DEEPINFER_PHASE_SECONDS=1800
unset TASK18_DEEPINFER_SEED_RUN
printf 'running-cold256-prefill12288-any8\n' >candidate.phase
bash arm/launch.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$root"/deepinfer-pr285/single-run.* ]]
grep -F "max_num_batched_tokens=12288" "$run/engine.log" >/dev/null
cmp -- "$source_run/quality.json" "$run/quality.json"
cp -- "$run/quality.json" "$run/fixed-answer-262144.json"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$job" \
    --reference-tools "$root/aisbench-tools" --profiles 262144 >cold256-prefill12288-sqlite.json.next
mv -f -- cold256-prefill12288-sqlite.json.next cold256-prefill12288-sqlite.json
printf 'cold256-prefill12288-formal-and-quality-verified\n' >candidate.phase
