#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
model=$(realpath -- "$2")
pool=$(realpath -- "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$4")
cd "$root"
exec {guard}>quality.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >quality.exit.next
    mv -- quality.exit.next quality.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet quality-inputs.sha256
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
python3 -B prepare_relocated_metadata_quality.py "$root" "$root/candidate"
bash -n candidate/run_relocated_quality.sh
export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$root/candidate"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200
unset TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_RETRY_PROFILES
bash candidate/run_relocated_quality.sh "$model" "$pool" quality >candidate.log 2>&1
run=$(realpath -- "$(cat log/active-deepinfer-pr285-quality.txt)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
python3 -B - "$run/quality.json" <<'PY'
import json
from pathlib import Path
import sys

quality = json.loads(Path(sys.argv[1]).read_bytes())
assert quality['input_tokens'] == 131072 and len(quality['cases']) == 16 and len(quality['short_controls']) == 2
assert all(row['exact_rendered_answer'] for group in ('cases', 'short_controls') for row in quality[group])
PY
printf '%s\n' "$run" >quality.run
