#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
native=$(realpath -e -- "$3")
preceding=$(realpath -e -- "$4")
model=$(realpath -e -- "$5")
pool=$(realpath -e -- "$6")
legacy=$(realpath -e -- "$7")
audit=$(realpath -e -- "$8")
receipt_tools=$(realpath -e -- "$9")
cd -- "$job"
exec {lock}>pair.lock
flock -n "$lock"
[[ ! -e pair.exit && $(cat prepare.exit) == 0 && $(cat "$reference/pair.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-deepinfer-large-prefill-route\n' >pair.phase
pid=$(cat "$preceding/probe.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/probe.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/probe.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/probe.exit") == 0 ]] || exit 77

previous=$(realpath -e -- "$(cat "$reference/arm-1/active-run.path")")
root=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
(cd -- "$native" && sha256sum --check --strict --quiet SHA256SUMS)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
engine=6120bf6efb775b0f75f5ce3fcce6816ca7772ca8b95957e6b978059fb228ca84
printf '%s\n' "$engine  $native/_C.cpython-312-aarch64-linux-gnu.so" | sha256sum --check --strict
cmp -- arm-0/burst-inputs.sha256 arm-16/burst-inputs.sha256

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=262144
export TASK18_DEEPINFER_VOTE_BUNDLE="$native" TASK18_DEEPINFER_SLOT_VOTE=1
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=262144
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
unset TASK18_DEEPINFER_SEED_RUN

for limit in 0 16; do
    arm="$job/arm-$limit"
    [[ ! -e "$arm/active-run.path" ]]
    (cd -- "$arm" && sha256sum --check --strict --quiet burst-inputs.sha256 && sha256sum --check --strict --quiet packed-overlay.sha256)
    printf 'running-cold256-prefill-burst-limit-%s\n' "$limit" >pair.phase
    TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm" TASK18_DEEPINFER_BURST_LIMIT="$limit" \
        bash "$arm/launch.sh" "$model" "$pool" formal >"arm-$limit.log" 2>&1
    run=$(realpath -e -- "$(cat "$arm/active-run.path")")
    [[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
    cmp -- "$previous/fixed-answer-262144.json" "$run/fixed-answer-262144.json"
    python3 -B - "$run/prefill-vote-runtime.json" "$limit" "$engine" <<'PY'
import json
from pathlib import Path
import sys

path, limit, checksum = sys.argv[1:]
expected = dict(sha256=checksum, min_ready=0, slot_vote=True, any=8, regular=70,
                max_consecutive_prefill_steps=int(limit))
if json.loads(Path(path).read_bytes()) != expected:
    raise ValueError("The runtime does not reflect the pinned native build and burst setting")
PY
    cp -p -- "$run/prefill-vote-runtime.json" "arm-$limit-runtime.json"
    python3 -B "$audit" "$run" --engine deepinfer --profiles 262144 \
        --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" >"arm-$limit-sqlite.json.next"
    mv -f -- "arm-$limit-sqlite.json.next" "arm-$limit-sqlite.json"
done
printf 'cold256-prefill-burst-pair-qualified\n' >pair.phase
