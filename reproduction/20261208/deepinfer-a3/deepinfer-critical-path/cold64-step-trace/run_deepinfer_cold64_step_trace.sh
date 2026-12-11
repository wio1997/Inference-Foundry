#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
accepted=$(realpath -e -- "$2")
vote_bundle=$(realpath -e -- "$3")
trace_tools=$(realpath -e -- "$4")
model=$(realpath -e -- "$5")
pool=$(realpath -e -- "$6")
legacy=$(realpath -e -- "$7")
cd "$job"
exec {guard}>trace.lock
flock -n "$guard"
[[ ! -e trace.exit && ! -e arm && $(cat "$accepted/pacing.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >trace.exit.next
    mv -- trace.exit.next trace.exit
}
trap finish EXIT
trap 'exit 143' TERM

previous=$(realpath -e -- "$(cat "$accepted/arm/active-run.path")")
root=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' \
    "563f57727fe5506fe0ddbe510a6ed481587437edcad45776b6a9c7007e496ee9  $previous/aisbench/formal_65536_validated.json" \
    "43943a8b6f8efad9d54d7fdb257d3166f82947de6b0ce22ddf5d8433d328e714  $accepted/arm/launch.sh" \
    "b04ff2ec1ed8c45c885e8625d67537389047036cf9220270d1d47ba1b3578ea7  $accepted/arm/seed_physical_ca.py" \
    "e313ecdf1d415c0ec18aec6ca24b44299ee9d70a7e9cbcbd60636e3864b4e97d  $previous/packed-overlay.sha256" \
    "d04bc924501e79d3ef833396a97d1ba1fac1abc0e9fbc718f2b836c6d68742db  $vote_bundle/SHA256SUMS" |
    sha256sum --check --strict --quiet
cmp -- "$previous/packed-overlay.sha256" "$accepted/arm/packed-overlay.sha256"
(cd "$vote_bundle" && sha256sum --check --strict --quiet SHA256SUMS)
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd "$root" && sha256sum --check --strict --quiet peer-inputs.sha256)

printf '%s\n' staging >trace.phase
mkdir arm
cp -p -- "$accepted"/arm/{attention_backend.py,attention_prefill_packed.py,model-overlay.json,moe_candidate.py,packed-overlay.sha256,probe_deepinfer_head32_quality.py,run_xllm_aisbench.py} arm/
cp -a --reflink=auto -- "$accepted/arm/packed-source" arm/
python3 -B stage_decode_step_trace.py arm/packed-source >step-trace-binding.json
engine=arm/packed-source/deepinfer/engine/llm_engine.py
python3 -B "$trace_tools/prepare_request_draft_trace.py" "$engine" engine-request-trace.py >request-trace-binding.json
cp -- engine-request-trace.py "$engine"
cp -- "$trace_tools/task18_request_draft_trace.py" arm/packed-source/
python3 -B - "$accepted/arm" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1])
arm = Path('arm')
launch = (source / 'launch.sh').read_text()
flag = '    -e DEEPINFER_TASK18_PACKED_PREFILL=1\n'
assert launch.count(flag) == 1
flags = ('    -e DEEPINFER_TASK18_DECODE_STEP_TRACE_DIR=/run-task/decode-step-trace\n'
         '    -e DEEPINFER_TASK18_REQUEST_DRAFT_TRACE_DIR=/run-task/request-draft-trace\n')
(arm / 'launch.sh').write_text(launch.replace(flag, flag + flags, 1))
seed = (source / 'seed_physical_ca.py').read_text()
original = '007c8d3e8be49d199aea2176c64483994303f4ce9b0737ba7f6f0252977fa968'
direct_gather = 'e313ecdf1d415c0ec18aec6ca24b44299ee9d70a7e9cbcbd60636e3864b4e97d'
assert seed.count(original) == 1 and seed.count(direct_gather) == 1
seed = seed.replace(original, direct_gather).replace('Unexpected 128-row source overlay', 'Unexpected direct-gather source overlay')
compile(seed, 'seed_physical_ca.py', 'exec')
(arm / 'seed_physical_ca.py').write_text(seed)
PY
bash -n arm/launch.sh
(cd arm && sha256sum --check --strict --quiet packed-overlay.sha256)
sha256sum arm/{launch.sh,seed_physical_ca.py} "$engine" >trace-inputs.sha256

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=65536
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=65536
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_VOTE_BUNDLE="$vote_bundle" TASK18_DEEPINFER_VOTE_MINIMUM=0 TASK18_DEEPINFER_SLOT_VOTE=1
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf '%s\n' running-diagnostic >trace.phase
bash arm/launch.sh "$model" "$pool" formal >diagnostic.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' "$run" >run.path
cmp -- "$previous/fixed-answer-65536.json" "$run/fixed-answer-65536.json"
python3 -B extract_formal_trace.py "$run" --profile 65536 >request-counters.json.next
mv -- request-counters.json.next request-counters.json
printf '%s\n' diagnostic-and-fixed-answers-passed >trace.phase
