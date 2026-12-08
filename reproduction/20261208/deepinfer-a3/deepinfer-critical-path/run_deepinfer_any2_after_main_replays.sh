#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
deepinfer=$(realpath -- "$2")
preceding=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
control_audit=$(realpath -- "$7")
receipt_tools=$(realpath -- "$8")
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

sha256sum --check --strict --quiet pacing-inputs.sha256
pid=$(cat "$preceding/replay.pid")
deadline=$((SECONDS + 46800))
printf 'waiting-primary-xllm-four-tiers\n' >pacing.phase
until [[ -s "$preceding/replay.exit" ]]; do
    kill -0 "$pid" || [[ -s "$preceding/replay.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
if [[ $(cat "$preceding/replay.exit") != 0 ]]; then
    printf 'classify-xllm-predecessor-exit-before-device-reuse\n' >pacing.phase
    exit 76
fi
[[ $(cat "$deepinfer/queue.exit") == 0 && $(cat "$control_audit/collect.exit") == 0 ]]
(cd "$deepinfer" && sha256sum --check --strict --quiet peer-inputs.sha256)
(cd "$model" && sha256sum --check --strict --quiet "$deepinfer/model-controls.sha256")

python3 -B - "$control_audit/four-native-receipts.json" <<'PY' >control64-summary.json
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_bytes())
assert report["engine"] == "deepinfer"
phases = [x for x in report["phases"] if x["input_tokens"] == 65536]
assert len(phases) == 2
formal, = (x for x in phases if x["phase"] == "formal")
assert formal["valid_requests"] == 32 and not formal["steady_activity"]["observed_activity"]
quality, = (x for x in report["fixed_answer_quality"] if x["input_tokens"] == 65536)
assert quality["fixed_answer_exact"] == 16 and quality["short_positive_controls_exact"] == 2
print(json.dumps({"output_tps":formal["output_tokens_per_s"],"quality":quality},indent=2))
PY

arm="$stage/arm"
export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$deepinfer/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=65536 TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-native-cold64-any2\n' >pacing.phase
bash "$arm/run_yoco140_alltoall_any2.sh" "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat "$arm/active-run.path")")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$deepinfer/aisbench-tools" --profiles 65536 >candidate-native-cold64.json.next
mv -f -- candidate-native-cold64.json.next candidate-native-cold64.json
printf 'candidate-formal-and-quality-independently-verified\n' >pacing.phase
