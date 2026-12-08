#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
preceding=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
overlay_source=$(realpath -- "$7")
cd -- "$job"
exec {guard}>trace.lock
flock -n "$guard"
finish() {
    local rc=$?
    printf '%s\n' "$rc" >trace.exit.next
    mv -f -- trace.exit.next trace.exit
}
trap finish EXIT
trap 'exit 143' TERM

runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
gate="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
printf '%s\n' \
  "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
  "95c142f921a30bc4d048382cef21bb4faaeea0ee16efa83859d3dff762cf43c3  $overlay_source/deepseek_v41.py" \
  "c7b5b0a0561928e780ca7fb38bd6d1962583046f7e7a8326bc05740b494a413e  $overlay_source/run_xllm_aisbench.py" \
  "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $gate" |
  sha256sum --strict --check
(cd -- "$model" && sha256sum --strict --check "$root/model-controls.sha256")
(cd -- "$root" && sha256sum --strict --check workload.sha256)
engine_sha=$(python3 -B - engine-build.json <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_bytes())
assert report["baseline_engine_sha256"] == "824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633"
assert report["baseline_dependencies_rpaths_and_dynamic_symbols_unchanged"]
print(report["diagnostic_engine_sha256"])
PY
)
printf '%s  xllm\n' "$engine_sha" | sha256sum --strict --check
printf 'Diagnostic trace. Do not include this run in performance scoring.\n' >measurement-scope.txt

printf 'waiting-for-deepinfer-any4\n' >trace.phase
pid=$(cat "$preceding/pacing.pid")
deadline=$((SECONDS + 46800))
until [[ -s "$preceding/pacing.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/pacing.exit") == 0 ]]

stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
cp --reflink=auto --preserve=mode -- xllm "$stage/xllm"
cp -- "$overlay_source/run_xllm_aisbench.py" "$overlay_source/deepseek_v41.py" "$stage/"
trace_runner="$root/run-pr3011-prefill-trace-${stage##*.}.sh"
python3 -B - "$runner" "$trace_runner" <<'PY'
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
text = source.read_text()
anchor = '-e "XLLM_COLOCATED_DECODE_AFTER_PREFILL=$TASK18_XLLM_PR3011_DECODE_OPPORTUNITY")'
assert text.count(anchor) == 1
text = text.replace(anchor, anchor[:-1] + ' -e XLLM_COLD256_PREFILL_TRACE=1)')
with destination.open("x") as stream:
    stream.write(text)
PY
bash -n "$trace_runner"
printf '%s\n' "$stage" >cold256-stage.path
printf 'capturing-cold256-prefill-decisions\n' >trace.phase
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_PR3011_KV_HEADROOM=1 TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=1
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700
unset TASK18_XLLM_PR3011_TRITON_SEED
TASK18_XLLM_PR3011_RUN_STAGE="$stage" TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$gate" \
    TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py" \
    TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm" TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" \
    bash "$trace_runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 262144 >cold256.log 2>&1
run=$(cat "$stage/run.path")
printf '%s\n' "$run" >cold256-run.path
grep -qF '[cold256_prefill_trace] event=selected' "$run/rank-0.log"
printf 'cold256-prefill-decisions-captured\n' >trace.phase
