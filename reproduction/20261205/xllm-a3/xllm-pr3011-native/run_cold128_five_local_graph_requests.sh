#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
probe=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
auditor=$(realpath -- "$7")
receipt_tools=$(realpath -- "$8")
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

[[ $(cat "$probe/probe.exit") == 0 ]]
probe_run=$(realpath -- "$(cat "$probe/run.path")")
[[ "$probe_run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ -z $(docker ps -aq --filter "name=task18-xllm-${probe_run##*/}") ]]
parent="$root/pr3011-cold-tier.706PO3"
original="$root/run-pr3011-colocated-dp-dspark-706PO3.sh"
printf '%s\n' \
    "100be7ceec318545219226bc1c0b7b45778687044afb959f6953a0ce15375800  $probe/decode-routes.json" \
    "5da6ec3f6d74f81fdb7d98ac21e8f3f1dd10db80171a350f33b1c615f44449c2  $probe/diagnostic-sqlite.json" \
    "0f140eff0467b974b28016548340a4cddbebbe395096947ec077ab629569bc1f  $original" \
    "563945261bb7d7a6e62527382149caa389da88ab32406a0e50b5cada1a9596fd  $parent/xllm" \
    "992bb01436183d1e270654ad6449c62cd730261139ddea09d9a926cf68f799f8  $parent/deepseek_v41.py" \
    "abaac5f8c9e505b0f59917802455e488f53ac76c07485a223ef5445984bbbd2f  $parent/deepseek_v41_engram.py" \
    "c7b5b0a0561928e780ca7fb38bd6d1962583046f7e7a8326bc05740b494a413e  $parent/run_xllm_aisbench.py" \
    "f673e8ee49e887d4d4c188fbeff25b21df17ab085b10e84703ca71fd9a43bf08  $parent/runtime_table/prefill_swa.py" \
    "f8d9e5b811c91ceaab8cea37e01f9656b5f967b2a2dd7cde995a691e1bc52f10  $parent/runtime_table/private_swa.py" \
    "fbb0900bad582a7ba0a6c8fec018aeea6b2d6c6c4f699294026979c2375b477b  $parent/triton-seed/seed-manifest.json" \
    "23c79190831a563a270e0373a245d9114e9b2885caf32771d8c3de707179f64d  $auditor" |
    tee candidate-inputs.sha256 | sha256sum --check --strict
sha256sum --check --strict upload.sha256
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
printf '%s\n' "$stage" >candidate-stage.path
cp --reflink=auto --preserve=mode -- "$parent/xllm" "$stage/"
cp -a -- "$parent/runtime_table" "$parent/run_xllm_aisbench.py" "$stage/"
package="$root/reference-images/xllm-a3-pr3011/package/xllm/python/model_executor"
python3 -B prepare_xllm_decode_graph_capacity.py "$package/executor.py" "$stage/executor.py"
printf '%s  %s\n' b5160ab06e904aa11a26997c6e0af755c5bfd3ec4e243a22751e4b6842a5eb5d "$stage/executor.py" |
    sha256sum --check --strict
runner="$root/run-pr3011-cold128-graph25-${stage##*.}.sh"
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

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$parent/deepseek_v41_engram.py"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$parent/deepseek_v41.py"
export TASK18_XLLM_PR3011_TRITON_SEED="$parent" TASK18_XLLM_PR3011_KV_HEADROOM=1
printf 'running-cold128-five-local-graph-requests\n' >candidate.phase
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 131072 >benchmark.log 2>&1
run=$(realpath -- "$(cat "$stage/run.path")")
[[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
cmp "$probe_run/fixed-answer-131072.json" "$run/fixed-answer-131072.json"
for rank in {0..15}; do
    grep -qF 'TASK18 V4.1 Decode graph reserves 5 local verification requests' "$run/rank-$rank.log"
done
python3 -B "$auditor" "$run" --engine xllm --profiles 131072 \
    --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" >cold128-graph25-sqlite.json
printf 'cold128-five-local-graph-requests-formal-and-quality-verified\n' >candidate.phase
