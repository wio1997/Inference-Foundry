#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
previous=$(realpath -- "$2")
previous_manifest=$(realpath -- "$3")
xllm=$(realpath -- "$4")
deepinfer=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
receipt_tools=$(realpath -- "$9")
control=$(realpath -- "${10}")
cd -- "$stage"

exec {guard}>pacing.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pacing.exit.next
    mv -f -- pacing.exit.next pacing.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$previous/pacing.exit") == 0 && $(cat "$deepinfer/queue.exit") == 0 ]]
printf '%s\n' \
    "857451047ade93de09917dbc6d98a70df12732ac4575d5eea5a522649db1ea1e  $previous/pacing-inputs.sha256" \
    "a245800bae9cee4d0980537281fbea08b7d0f091266a835a2e4a1608c86f7f72  $previous/candidate-native-long.json" \
    "834e386899cfa77cfbc54c0175281c09adea577b66f89677972e60f0d92e0e08  $previous_manifest" \
    "89f5ee37dcb08b31b8ec0dadf957532651763f831390646dc7442444d3020d14  $control" |
    sha256sum --strict --check
(cd -- "$previous" && sha256sum --strict --check --quiet pacing-inputs.sha256)
(cd -- "$deepinfer" && sha256sum --strict --check --quiet peer-inputs.sha256)
(cd -- "$model" && sha256sum --strict --check --quiet "$deepinfer/model-controls.sha256")
(cd -- "$previous/arm/packed-source" && sha256sum --strict --check --quiet "$previous_manifest")

mkdir arm
while read -r _ rel; do
    cp -p -- "$previous/$rel" "$rel"
done <"$previous/pacing-inputs.sha256"
cp -p -- "$previous/pacing-inputs.sha256" .
cp -a --reflink=auto -- "$previous/arm/packed-source" arm/
sha256sum --strict --check --quiet pacing-inputs.sha256
(cd -- arm/packed-source && sha256sum --strict --check --quiet "$previous_manifest")

printf 'waiting-for-xllm-cold256-terminal\n' >pacing.phase
pid=$(cat "$xllm/trace.pid")
deadline=$((SECONDS + 10800))
until [[ -s "$xllm/trace.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$xllm/trace.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
# A failed predecessor needs review of its device ownership before moving the lease.
[[ $(cat "$xllm/trace.exit") == 0 ]] || exit 77

export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$deepinfer/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-native-cold32-any4\n' >pacing.phase
bash arm/run_yoco140_alltoall_any4.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat arm/active-run.path)")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$deepinfer/aisbench-tools" --profiles 32768 >candidate-native-cold32.json.next
python3 -B - "$control" candidate-native-cold32.json.next <<'PY'
import json
import sys
from pathlib import Path

control, candidate = (json.loads(Path(path).read_bytes()) for path in sys.argv[1:])
for report in (control, candidate):
    assert report["engine"] == "deepinfer"
    formal, = (row for row in report["phases"] if row["phase"] == "formal" and row["input_tokens"] == 32768)
    warmup, = (row for row in report["phases"] if row["phase"] == "warmup" and row["input_tokens"] == 32768)
    assert (warmup["valid_requests"], formal["valid_requests"]) == (16, 32)
    assert formal["output_tokens_per_request"] == warmup["output_tokens_per_request"] == 1024
    assert not any(row["steady_activity"]["observed_activity"] for row in (formal, warmup))
    quality, = (row for row in report["fixed_answer_quality"] if row["input_tokens"] == 32768)
    assert (quality["fixed_answer_exact"], quality["short_positive_controls_exact"]) == (16, 2)
PY
mv -f -- candidate-native-cold32.json.next candidate-native-cold32.json
printf 'cold32-formal-and-quality-independently-verified\n' >pacing.phase
