#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
source_run=$(realpath -e -- "$2")
diagnostic_elf=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
mode=${7:-scheduler}
[[ "$mode" == scheduler || "$mode" == host-forward ]]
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

sha256sum --strict --check upload.sha256
python3 -B - <<'PY'
from runpy import run_path

completion = run_path('analyze_xllm_completion_window.py')['COMPLETION']
if not {'stamp', 'id', 'max', 'input', 'hits', 'output', 'ttft', 'total'} <= completion.groupindex.keys():
    raise ValueError('The completion parser is missing required trace fields')
PY
[[ $(cat "$source_run/repeat.exit") == 0 ]]
original_run=$(realpath -e -- "$(cat "$source_run/repeat-run.path")")
root=$(dirname -- "$original_run")
base_runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
overlay="$root/cold32-separate-shared-prefill.artW46"
seed="$root/pr3011-triton-seed.MbGYxJ"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=4c653544d82250a2e9e0ad3d6fec02166812dc33a224e4680def2c4b2816b675
printf '%s\n' \
    "88ed1bc840746e3c614630687e1987ecd9303413f395d445480fec920723f16c  $source_run/repeat-sqlite.json" \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $base_runner" \
    "$engine_sha  $diagnostic_elf" \
    "76964d1b98b3fa3c8b1431db389297a7f7c9ce841ac535b672c9006198ef5001  $overlay/deepseek_v41.py" \
    "9b5a121dd9ec4810a8ed861e101115a6468de4a2ea8a97714076fa55209ef3a2  $overlay/run_xllm_aisbench.py" \
    "7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" |
    sha256sum --check --strict
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

stage=$(mktemp -d -- "$root/pr3011-cold-tier.XXXXXX")
runner=$(mktemp -- "$root/run-cold32-first-wave-trace.XXXXXX.sh")
cp --reflink=auto --preserve=mode -- "$diagnostic_elf" "$stage/xllm"
cp -p -- "$overlay/deepseek_v41.py" "$stage/"
if [[ "$mode" == host-forward ]]; then
    executor="$root/reference-images/xllm-a3-pr3011/package/xllm/python/model_executor/executor.py"
    python3 -B prepare_xllm_host_forward_trace.py "$executor" "$stage/executor.py" >executor-trace-overlay.json
fi
python3 -B - "$base_runner" "$runner" "$overlay/run_xllm_aisbench.py" "$stage/run_xllm_aisbench.py" "$mode" <<'PY'
from pathlib import Path
import sys

launch, derived, client, wave_client = map(Path, sys.argv[1:5])
code = launch.read_text()
anchor = '-e "XLLM_COLOCATED_DECODE_AFTER_PREFILL=$TASK18_XLLM_PR3011_DECODE_OPPORTUNITY")'
if code.count(anchor) != 1 or 'XLLM_COLD32_PREFILL_TRACE' in code:
    raise ValueError('Unexpected scheduler trace launch boundary')
extra = ' -e XLLM_COLD32_PREFILL_TRACE=1'
if sys.argv[5] == 'host-forward':
    extra += (' -e XLLM_TASK18_HOST_FORWARD_TRACE=1'
              ' -v "$pr3011_run_stage/executor.py:$package/xllm/python/model_executor/executor.py:ro"')
derived.write_text(code.replace(anchor, anchor[:-1] + extra + ')'))
source = client.read_text()
full = "for phase, count in (('warmup', 16), ('formal', 32)):"
if source.count(full) != 1:
    raise ValueError('Unexpected frozen workload loop')
code = source.replace(full, "for phase, count in (('warmup', 16),):")
compile(code, str(wave_client), 'exec')
wave_client.write_text(code)
PY
bash -n "$runner"
sha256sum "$runner" "$stage/run_xllm_aisbench.py" >diagnostic-launchers.sha256
printf '%s\n' "$stage" >stage.path

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_XLLM_DEVICE_WAIT_SECONDS=2700
export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0 TASK18_XLLM_PR3011_KV_HEADROOM=0
export TASK18_XLLM_PR3011_TRITON_SEED="$seed" TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py" TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm" TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha"
printf 'running-selected-cold32-first-wave-trace\n' >trace.phase
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 >serving.log 2>&1
run=$(realpath -e -- "$(cat "$stage/run.path")")
[[ "$run" == "$root/xllm-a3-pr3011-run."* ]]
python3 -B audit_cold32_prefill_trace.py "$run" summarize_cold256_prefill_trace.py \
    analyze_xllm_completion_window.py --server-timezone Asia/Shanghai --phase warmup >first-wave-trace.json.next
mv -f -- first-wave-trace.json.next first-wave-trace.json
if [[ "$mode" == host-forward ]]; then
    python3 -B audit_xllm_host_forward_envelopes.py "$run" first-wave-trace.json >host-forward-trace.json.next
    mv -f -- host-forward-trace.json.next host-forward-trace.json
fi
printf '%s\n' "$run" >run.path
printf 'selected-cold32-first-wave-trace-captured\n' >trace.phase
