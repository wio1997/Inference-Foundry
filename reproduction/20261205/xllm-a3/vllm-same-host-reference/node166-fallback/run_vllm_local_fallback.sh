#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e -- "$1")
model=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
legacy=$(realpath -e -- "$4")
cd -- "$work"
exec {guard}>vllm-fallback.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >vllm-reference.exit.next
    mv -f -- vllm-reference.exit.next vllm-reference.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat vllm-stage.exit) == 0 ]]
stage=$(realpath -e -- "$(cat vllm-stage.path)")
[[ "$stage" == "$work/"* && $(cat "$stage/preflight.exit") == 0 ]]
(cd "$stage" && sha256sum --check --strict --quiet SHA256SUMS)
python3 -B - vllm-stage-runtime-verified.json <<'PY'
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_bytes())
counts = tuple(data[key] for key in (
    'frozen_dataset_files_verified', 'weight_controls_verified', 'dry_benchmark_commands_verified'))
if counts != (8, 6, 8):
    raise ValueError(f'Unexpected fallback reference preflight coverage: {counts}')
PY
export TASK18_VLLM_SPEC4_ROOT="$stage" TASK18_LEGACY_NPU_LOCK_DIR="$legacy" local_tools="$stage"
export TASK18_VLLM_SPEC4_PROFILES='32768 65536 131072 262144' TASK18_MAX_IDLE_HBM_MIB=16384
touch -- "$stage/benchmark.lock"
printf 'starting-four-proposal-fallback-reference\n' >vllm-reference.phase
bash "$stage/run_vllm_four_proposals.sh" "$model" "$pool" "$stage/benchmark.lock"
printf 'four-proposal-fallback-reference-completed\n' >vllm-reference.phase
