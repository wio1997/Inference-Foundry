#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd "$job"
exec {guard}>trace.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trace.exit.next
    mv -f -- trace.exit.next trace.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$control/pacing.exit") == 0 ]]
predecessor=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
root=${predecessor%/deepinfer-pr285/*}
[[ "$predecessor" == "$root/deepinfer-pr285/single-run."* ]]
[[ -z $(docker ps --filter "name=task18-deepinfer285-${predecessor##*.}" --format '{{.Names}}') ]]
printf '%s\n' \
    "2e6a3af668f80651fd1856bd4a102c0db52c391d9a4bc3a516081183526dde63  $control/candidate-native-cold128.json" \
    "c5a44bac708bdbaa333f78b7f64d24756ff4bfffd7b7f7205ba7a7ab2b3b6b48  $predecessor/aisbench/formal_131072_validated.json" \
    "f7b5c45b76ff570af5edf922f6214b237d5d0e59feb0e01309bcdba7cebe9ca0  $control/arm/seed_physical_ca.py" \
    "3048ef61a9bb6bb5f4b5e15edd8d582afbce138e995e085e97e2630834075273  $control/arm/run_yoco140_alltoall_any8.sh" |
    sha256sum --check --strict --quiet
(cd "$control/arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd "$root" && sha256sum --check --strict --quiet peer-inputs.sha256)

printf '%s\n' staging-cold128-direct-tail-trace >trace.phase
mkdir arm
cp -p -- "$control"/arm/{attention_backend.py,attention_prefill_packed.py,model-overlay.json,moe_candidate.py,packed-overlay.sha256,probe_deepinfer_head32_quality.py,run_xllm_aisbench.py,seed_physical_ca.py} arm/
cp -a --reflink=auto -- "$control/arm/packed-source" arm/
engine=arm/packed-source/deepinfer/engine/llm_engine.py
[[ $(realpath -e -- "$engine") == "$job/$engine" ]]
python3 -B prepare_request_draft_trace.py "$engine" engine-request-trace.py >request-trace-review.json
python3 -B prepare_draft_prefix_trace.py engine-request-trace.py engine-prefix-trace.py --work-dir "$job" >prefix-trace-review.json
cp -- engine-prefix-trace.py "$engine"
cp -- task18_request_draft_trace.py task18_draft_prefix_trace.py arm/packed-source/
launcher=arm/run_cold128_direct_trace.sh
python3 -B - "$control/arm/run_yoco140_alltoall_any8.sh" "$launcher" arm/seed_physical_ca.py <<'PY'
from pathlib import Path
import sys

source, output, seed = map(Path, sys.argv[1:])
old = '    -e DEEPINFER_TASK18_PACKED_PREFILL=1\n'
additions = (
    '    -e DEEPINFER_TASK18_REQUEST_DRAFT_TRACE_DIR=/run-task/request-draft-trace\n'
    '    -e DEEPINFER_TASK18_PREFIX_TRACE_DIR=/run-task/draft-prefix-trace\n'
    '    -e DEEPINFER_TASK18_PREFIX_TRACE_INPUT_SHA256=4c74de91d9443a8758dede4f8872d588eca3b96d4d8ad724c7046c2e1506a538\n'
)
text = source.read_text()
assert text.count(old) == 1
output.write_text(text.replace(old, old + additions, 1))
helper = seed.read_text()
match = 'if digest(source / "packed-overlay.sha256") != "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285":'
child = 'if digest(source / "packed-overlay.sha256") != "f6452b80769b888ef2858e05eacb2d0e45fc94066c80c8fd71a01e0a28f0a61e":'
assert helper.count(match) == 1 and helper.count(child) == 0
helper = helper.replace(match, child, 1)
compile(helper, seed.name, "exec")
seed.write_text(helper)
PY
bash -n "$launcher"
(cd arm && sha256sum --check --strict --quiet packed-overlay.sha256)
sha256sum "$launcher" "$engine" arm/packed-source/task18_{request_draft,draft_prefix}_trace.py arm/seed_physical_ca.py >trace-overlay.sha256

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$predecessor" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=131072
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=131072 TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf '%s\n' running-cold128-direct-tail-diagnostic >trace.phase
bash "$launcher" "$model" "$pool" formal >diagnostic.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' "$run" >run.path
cmp -- "$predecessor/fixed-answer-131072.json" "$run/fixed-answer-131072.json"
python3 -B extract_formal_draft_trace_rank_identity.py "$run" >cold128-per-request-draft-trace.json
python3 -B - "$run/draft-prefix-trace" <<'PY'
import json,sys
from pathlib import Path
rows=[json.loads(p.read_bytes()) for p in Path(sys.argv[1]).glob("draft-prefix-*.json")]
assert len(rows)==1 and rows[0]["complete_prefix"] and len(rows[0]["positions"])==32
assert rows[0]["prompt_token_prefix_sha256"]=="4c74de91d9443a8758dede4f8872d588eca3b96d4d8ad724c7046c2e1506a538"
PY
printf '%s\n' cold128-direct-tail-diagnostic-complete >trace.phase
