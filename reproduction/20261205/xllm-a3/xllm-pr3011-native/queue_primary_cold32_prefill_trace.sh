#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
control=$(realpath -- "$3")
preceding=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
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

[[ $(cat "$control/pair.exit") == 0 ]]
reference=$(realpath -- "$(cat "$control/option-0-run.path")")
[[ "$reference" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(cat "$reference/exclusive-decode-opportunity.txt") == 0 ]]
runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
seed="$root/pr3011-triton-seed.MbGYxJ"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
printf '%s\n' \
    "1dd96a3852b53398cf15fd48b5be463a0a922e2bee3b9642d97286e41dbb9b1b  $control/option-0-sqlite.json" \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" |
    tee control.sha256 | sha256sum --check --strict
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
printf 'Diagnostic Prefill decision trace. Exclude this run from performance scoring.\n' >measurement-scope.txt
printf 'waiting-for-primary-sglang-cold128-terminal\n' >trace.phase
pid=$(cat "$preceding/queue.pid")
deadline=$((SECONDS+36000))
until [[ -s "$preceding/queue.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/queue.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/queue.exit") == 0 ]] || exit 77

peer=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -o "UserKnownHostsFile=$job/known_hosts")
printf -v rsh '%q ' "${peer[@]}"
source=$8
printf 'receiving-arm64-cold32-prefill-trace-engine\n' >trace.phase
ionice -c 3 nice -n 16 rsync -a --partial --bwlimit=20M -e "$rsh" "$source/stage/xllm" "$source/stage/engine-build.json" "$source/build.exit" .
[[ $(cat build.exit) == 0 ]]
engine_sha=4c653544d82250a2e9e0ad3d6fec02166812dc33a224e4680def2c4b2816b675
printf '%s\n' "$engine_sha  xllm" \
    "5e97f2fa0b1446ec9d05086b59e275911c0421b5af1403519e61cbea82b1f92c  engine-build.json" |
    sha256sum --strict --check

stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
cp --reflink=auto --preserve=mode -- xllm "$stage/xllm"
printf '%s\n' "$stage" >cold32-stage.path
trace_runner="$root/run-pr3011-cold32-prefill-trace-${stage##*.}.sh"
python3 -B - "$runner" "$trace_runner" <<'PY'
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
code=source.read_text()
anchor='-e "XLLM_COLOCATED_DECODE_AFTER_PREFILL=$TASK18_XLLM_PR3011_DECODE_OPPORTUNITY")'
assert code.count(anchor)==1 and "XLLM_COLD32_PREFILL_TRACE" not in code
with destination.open("x") as stream:
    stream.write(code.replace(anchor,anchor[:-1]+" -e XLLM_COLD32_PREFILL_TRACE=1)"))
PY
bash -n "$trace_runner"
sha256sum "$trace_runner" >trace-launcher.sha256
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0 TASK18_XLLM_DEVICE_WAIT_SECONDS=2700
export TASK18_XLLM_PR3011_RUN_STAGE="$stage" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm"
export TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" TASK18_XLLM_PR3011_TRITON_SEED="$seed"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
printf 'capturing-primary-cold32-prefill-decisions\n' >trace.phase
bash "$trace_runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 >benchmark.log 2>&1
run=$(realpath -- "$(cat "$stage/run.path")")
printf '%s\n' "$run" >cold32-run.path
cmp -- "$reference/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
grep -qF '[cold32_prefill_trace] event=selected' "$run/rank-0.log"
printf 'primary-cold32-prefill-decisions-captured\n' >trace.phase
