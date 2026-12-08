#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
control=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
auditor=$(realpath -- "$7")
receipt_tools=$(realpath -- "$8")
predecessor=$(realpath -- "$9")
cd -- "$job"
exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >candidate.exit.next
    mv -f -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$control/pair.exit") == 0 ]]
control_run=$(realpath -- "$(cat "$control/option-0-run.path")")
[[ "$control_run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(cat "$control_run/exclusive-decode-opportunity.txt") == 0 ]]
[[ -z $(docker ps -aq --filter "name=task18-xllm-${control_run##*/}") ]]
parent="$root/pr3011-cold-tier.Anrq2y"
original="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
seed="$root/pr3011-triton-seed.MbGYxJ"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
printf '%s\n' \
    "1dd96a3852b53398cf15fd48b5be463a0a922e2bee3b9642d97286e41dbb9b1b  $control/option-0-sqlite.json" \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $original" \
    "$engine_sha  $parent/xllm" \
    "7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" \
    "23c79190831a563a270e0373a245d9114e9b2885caf32771d8c3de707179f64d  $auditor" |
    tee candidate-inputs.sha256 | sha256sum --check --strict
sha256sum --check --strict upload.sha256
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
printf '%s\n' "$stage" >candidate-stage.path
cp --reflink=auto --preserve=mode -- "$parent/xllm" "$stage/"
package="$root/reference-images/xllm-a3-pr3011/package/xllm/python/model_executor"
python3 -B prepare_xllm_decode_graph_capacity.py "$package/executor.py" "$stage/executor.py"
printf '%s  %s\n' b5160ab06e904aa11a26997c6e0af755c5bfd3ec4e243a22751e4b6842a5eb5d "$stage/executor.py" |
    sha256sum --check --strict
runner="$root/run-pr3011-cold32-graph25-${stage##*.}.sh"
python3 -B - "$original" "$runner" <<'PY'
from pathlib import Path
import sys

source, output = map(Path, sys.argv[1:])
raw = source.read_text()
anchor = "python_overlays=()\n"
assert raw.count(anchor) == 1
addition = '''python_overlays+=(
  -e XLLM_TASK18_V41_DECODE_GRAPH_FIVE_LOCAL_REQUESTS=1
  -v "$pr3011_run_stage/executor.py:$package/xllm/python/model_executor/executor.py:ro"
)
'''
ready = 'date -Iseconds >"$run/smoke-passed"\n'
assert raw.count(ready) == 1
capacity_check = '''for rank in {0..15}; do
    if ! grep -qF 'TASK18 V4.1 Decode graph reserves 5 local verification requests' "$run/rank-$rank.log"; then
        printf 'The 25-row Decode graph reservation did not activate on rank %s\n' "$rank" >&2
        exit 78
    fi
done
'''
with output.open("x") as stream:
    stream.write(raw.replace(anchor, anchor + addition).replace(ready, ready + capacity_check))
PY
bash -n "$runner"
sha256sum "$runner" >candidate-launcher.sha256

printf 'waiting-for-primary-deepinfer-any8-terminal\n' >candidate.phase
pid=$(cat "$predecessor/pacing.pid")
deadline=$((SECONDS+18000))
until [[ -s "$predecessor/pacing.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$predecessor/pacing.exit") == 0 ]] || exit 77

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram" TASK18_XLLM_PR3011_TRITON_SEED="$seed"
export TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm"
export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0
printf 'running-primary-cold32-five-local-graph-requests\n' >candidate.phase
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 >benchmark.log 2>&1
run=$(realpath -- "$(cat "$stage/run.path")")
[[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
cmp -- "$control_run/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
for rank in {0..15}; do
    grep -qF 'TASK18 V4.1 Decode graph reserves 5 local verification requests' "$run/rank-$rank.log"
done
for rank in {0..15}; do
    captures=$(grep -cF 'ACL graph captured: model=DeepseekV41Model bucket=25 ' "$run/rank-$rank.log" || true)
    first_replays=$(grep -cF 'ACL graph first replay: model=DeepseekV41Model bucket=25 ' "$run/rank-$rank.log" || true)
    printf '%s %s %s\n' "$rank" "$captures" "$first_replays"
done >graph25-rank-activation.txt
python3 -B "$auditor" "$run" --engine xllm --profiles 32768 \
    --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" >cold32-graph25-sqlite.json
printf 'cold32-five-local-graph-requests-formal-and-quality-verified\n' >candidate.phase
