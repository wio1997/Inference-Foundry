#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
staged=$(realpath -e -- "$2")
failed=$(realpath -e -- "$3")
control=$(realpath -e -- "$4")
model=$(realpath -e -- "$5")
pool=$(realpath -e -- "$6")
legacy=$(realpath -e -- "$7")
receipt_tools=$(realpath -e -- "$8")
cd -- "$job"
exec {guard}>pacing.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pacing.exit.next
    mv -f -- pacing.exit.next pacing.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$staged/pacing.exit") == 77 && $(cat "$failed/pair.exit") == 1 ]]
grep -Fq 'RuntimeError: Phases with compilation excluded from steady-state scoring: formal_32768' "$failed/arm-1.log"
bad_stage=$(realpath -e -- "$(cat "$failed/arm-1-stage.path")")
bad_run=$(realpath -e -- "$(cat "$bad_stage/run.path")")
if docker inspect "task18-xllm-${bad_run##*/}" >/dev/null 2>&1; then
    exit 73
fi
python3 -B - "$bad_run/aisbench" <<'PY'
import json
from pathlib import Path
import sys

p = Path(sys.argv[1])
first = json.loads((p / "compile_flagged_attempts/formal_32768_try1/formal_32768_validated.json").read_text())
final = json.loads((p / "formal_32768_validated.json").read_text())
if any(r["request"]["successful"] != 32 for r in (first, final)):
    raise ValueError("An earlier attempt was interrupted")
if not first["changed_compile_artifacts"] or final["steady_activity_passed"]:
    raise ValueError("The prior controller did not report the observed compile exclusion")
samples = [json.loads(line) for line in (p / "ownership.jsonl").read_text().splitlines()]
if not samples or any(row["task_pids"] != 16 or row["foreign_processes"] for row in samples):
    raise ValueError("Ownership does not support the verified handoff")
PY

arm="$staged/arm"
[[ ! -e "$arm/active-run.path" ]]
launcher="$arm/run_yoco140_alltoall_any8_index_fused.sh"
printf '%s\n' "e73cd4cd872efebc3ccab6f73aa3ad7ae3bdb4d4a7e1d8427afbb6844ba78bd2  $launcher" |
    sha256sum --check --strict
(cd -- "$arm" && sha256sum --check --quiet --strict packed-overlay.sha256)
previous=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
deepinfer=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$deepinfer/deepinfer-pr285/single-run."* ]]
(cd -- "$model" && sha256sum --check --strict --quiet "$deepinfer/model-controls.sha256")

export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=131072
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=131072
export TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'running-prepared-cold128-packed-index-fusion\n' >pacing.phase
bash "$launcher" "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -e -- "$(cat "$arm/active-run.path")")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
printf '%s\n' "$run" >run.path
grep -Fq 'max_num_batched_tokens=8192' "$run/engine.log"
cmp -- "$previous/fixed-answer-131072.json" "$run/fixed-answer-131072.json"
test -s "$run/physical-ca-compile-seed.json"
test -n "$(find "$run/triton" -type f -name '*_pack_pages*.npubin' -print -quit)"
python3 -B "$staged/audit_native_four_tier_receipts.py" "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$deepinfer/aisbench-tools" --profiles 131072 >candidate-native-cold128.json.next
mv -f -- candidate-native-cold128.json.next candidate-native-cold128.json
printf 'primary-cold128-packed-index-fusion-formal-and-quality-verified\n' >pacing.phase
