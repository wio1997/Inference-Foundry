#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
measured=$(realpath -e -- "$2")
result=$(realpath -e -- "$3")
control=$(realpath -e -- "$4")
preceding=$(realpath -e -- "$5")
model=$(realpath -e -- "$6")
pool=$(realpath -e -- "$7")
legacy=$(realpath -e -- "$8")
cd -- "$job"
exec {guard}>trace.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >trace.exit.next
    mv -f -- trace.exit.next trace.exit
}
trap finish EXIT
trap 'exit 143' TERM

test "$(cat "$result/pacing.exit")" = 0
sha256sum --check --strict upload.sha256
printf '%s\n' \
    "3818518dc27deaa4fc7bad9096b79aba2d7c4cb95f8dead9f76bf7a793c4cf53  $result/candidate-native-cold128.json" \
    "e73cd4cd872efebc3ccab6f73aa3ad7ae3bdb4d4a7e1d8427afbb6844ba78bd2  $measured/arm/run_yoco140_alltoall_any8_index_fused.sh" \
    "f9147a4edff8486fc3013bfc38520e0dfe6d27e9d7b724e58c00ed4c7f1e15fd  $measured/arm/seed_physical_ca.py" |
    sha256sum --check --strict
(cd -- "$measured/arm" && sha256sum --check --quiet --strict packed-overlay.sha256)
previous=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
deepinfer=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$deepinfer/deepinfer-pr285/single-run."* ]]
(cd -- "$model" && sha256sum --check --quiet --strict "$deepinfer/model-controls.sha256")
(cd -- "$deepinfer" && sha256sum --check --strict --quiet peer-inputs.sha256)

mkdir -- arm
for f in attention_backend.py attention_prefill_packed.py model-overlay.json moe_candidate.py \
    packed-overlay.sha256 probe_deepinfer_head32_quality.py run_xllm_aisbench.py seed_physical_ca.py; do
    cp -p -- "$measured/arm/$f" arm/
done
cp -a --reflink=auto -- "$measured/arm/packed-source" arm/
(cd -- arm && sha256sum --check --quiet --strict packed-overlay.sha256)
engine=arm/packed-source/deepinfer/engine/llm_engine.py
python3 -B prepare_request_draft_trace.py "$engine" llm_engine.instrumented.py >patch-evidence.json
cp -- llm_engine.instrumented.py "$engine"
cp -- task18_request_draft_trace.py arm/packed-source/task18_request_draft_trace.py

launcher=arm/run_yoco140_alltoall_any8_index_fused_trace.sh
python3 -B - "$measured/arm/run_yoco140_alltoall_any8_index_fused.sh" "$launcher" <<'PY'
from pathlib import Path
import sys

src, dst = map(Path, sys.argv[1:])
code = src.read_text()
old = "    -e DEEPINFER_TASK18_PACKED_INDEX_FUSED=1\n"
new = "    -e DEEPINFER_TASK18_REQUEST_DRAFT_TRACE_DIR=/run-task/request-draft-trace\n"
if code.count(old) != 1 or new in code:
    raise ValueError("Unexpected trace activation position")
dst.write_text(code.replace(old, old + new))
PY
bash -n "$launcher"
sha256sum "$launcher" "$engine" arm/packed-source/task18_request_draft_trace.py >trace-overlay.sha256

printf 'waiting-for-sglang-cold32-owner-count-terminal\n' >trace.phase
pid=$(cat "$preceding/handoff.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/handoff.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/handoff.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/handoff.exit") == 0 ]] || exit 77

sha256sum --check --quiet --strict trace-overlay.sha256
export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=131072
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=131072
export TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'running-cold128-draft-diagnostic\n' >trace.phase
bash "$launcher" "$model" "$pool" formal >diagnostic.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
printf '%s\n' "$run" >run.path
cmp -- "$previous/fixed-answer-131072.json" "$run/fixed-answer-131072.json"
python3 -B extract_formal_draft_trace.py "$run" >cold128-per-request-draft-trace.json
printf 'cold128-draft-diagnostic-complete\n' >trace.phase
