#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
qualified=$(realpath -- "$2")
trace=$(realpath -- "$3")
deepinfer=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
audit=$(realpath -- "$8")
receipt_tools=$(realpath -- "$9")
packed_manifest=$(realpath -- "${10}")
eligibility=${11:-}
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

[[ $(cat "$qualified/pacing.exit") == 0 && $(cat "$deepinfer/queue.exit") == 0 && $(cat "$audit/collect.exit") == 0 ]]
printf '%s\n' \
    "167f51951b7c702f9db3abcb3f532bed091ab594c857fa0333f3a4da64a35a0b  $qualified/candidate-native-cold64.json" \
    "d11959e06c3a19d14fc79a1c3144da582d0f4f1d9e7b8bfd4493db5869fb197d  $qualified/pacing-inputs.sha256" |
    sha256sum --strict --check
(cd -- "$qualified" && sha256sum --strict --check --quiet pacing-inputs.sha256)
(cd -- "$deepinfer" && sha256sum --strict --check --quiet peer-inputs.sha256)
(cd -- "$model" && sha256sum --strict --check --quiet "$deepinfer/model-controls.sha256")
python3 -B - "$audit/four-native-receipts.json" <<'PY'
import json, sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_bytes())
if report["engine"] != "deepinfer":
    raise ValueError("Expected the accepted same-host DeepInfer reference")
for size in (131072, 262144):
    formal, = (p for p in report["phases"] if p["phase"] == "formal" and p["input_tokens"] == size)
    quality, = (p for p in report["fixed_answer_quality"] if p["input_tokens"] == size)
    assert formal["valid_requests"] == 32 and not formal["steady_activity"]["observed_activity"]
    assert (quality["fixed_answer_exact"], quality["short_positive_controls_exact"]) == (16, 2)
PY

mkdir arm
while read -r expected rel; do
    if [[ "$rel" == arm/* || "$rel" == audit_native_four_tier_receipts.py ]]; then
        cp -p -- "$qualified/$rel" "$rel"
        printf '%s  %s\n' "$expected" "$rel"
    fi
done <"$qualified/pacing-inputs.sha256" >pacing-inputs.sha256
printf '%s  %s\n' 834e386899cfa77cfbc54c0175281c09adea577b66f89677972e60f0d92e0e08 \
    "$packed_manifest" | sha256sum --strict --check
(cd -- "$qualified/arm/packed-source" && sha256sum --strict --check --quiet "$packed_manifest")
cp -a --reflink=auto -- "$qualified/arm/packed-source" arm/
(cd -- arm/packed-source && sha256sum --strict --check --quiet "$packed_manifest")
sha256sum --strict --check pacing-inputs.sha256

printf 'waiting-for-xllm-cold256-trace\n' >pacing.phase
pid=$(cat "$trace/trace.pid")
deadline=$((SECONDS + 36000))
until [[ -s "$trace/trace.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$trace/trace.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
if [[ $(cat "$trace/trace.exit") != 0 ]]; then
    eligibility=$(realpath -- "${eligibility:?Expected a successful independent formal diagnostic review}")
    [[ $(cat "$eligibility/collect.exit") == 0 ]]
    trace_stage=$(cat "$trace/cold256-stage.path")
    trace_run=$(cat "$trace_stage/run.path")
    python3 -B - "$eligibility" "$trace_run/aisbench/formal_262144_validated.json" <<'PY'
from hashlib import sha256
from pathlib import Path
import json, sys

review, formal = map(Path, sys.argv[1:])
decision = json.loads((review / "recovery.json").read_bytes())
assert decision["outcome"] == "clean_formal_diagnostic_only"
result = json.loads((review / "cold256-prefill-decisions.json").read_bytes())
assert result["qualification_sha256"] == sha256(formal.read_bytes()).hexdigest()
PY
fi

export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$deepinfer/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES='131072 262144'
export TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-native-cold128-cold256-any4\n' >pacing.phase
bash arm/run_yoco140_alltoall_any4.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat arm/active-run.path)")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$deepinfer/aisbench-tools" --profiles 131072 262144 >candidate-native-long.json.next
mv -f -- candidate-native-long.json.next candidate-native-long.json
printf 'long-formal-and-quality-independently-verified\n' >pacing.phase
