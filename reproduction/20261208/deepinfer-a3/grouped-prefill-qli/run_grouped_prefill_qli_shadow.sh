#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
selected=$(realpath -e "$2")
model=$(realpath -e "$3")
pool=$(realpath -e "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$5")
mode=${6:-shadow}
[[ "$mode" == shadow || "$mode" == qualify || "$mode" == on ]]
cd "$job"
exec {guard}>grouped-serving.lock
flock -n "$guard"
[[ ! -e "$mode.exit" ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >"$mode.exit.next"
    mv -- "$mode.exit.next" "$mode.exit"
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$selected/pair.exit") == 0 ]]
previous="$selected/arm-1"
original=$(realpath -e "$(cat "$previous/active-run.path")")
export TASK18_DEEPINFER_TASK_ROOT=${original%/deepinfer-pr285/*}
[[ "$original" == "$TASK18_DEEPINFER_TASK_ROOT/deepinfer-pr285/single-run."* ]]
printf '%s  %s\n' \
    de95a97ae3dd720967aaa22c0742bfbc99ccaf8433c73fe16df116fd51ea533b "$original/fixed-answer-262144.json" \
    | sha256sum --check --strict --quiet
(cd "$model" && sha256sum --check --strict --quiet "$TASK18_DEEPINFER_TASK_ROOT/model-controls.sha256")
sha256sum --check --strict --quiet SHA256SUMS

printf 'staging-grouped-qli-on-selected-cold256\n' >"$mode.phase"
arm="$job/arm"
mkdir "$arm"
cp -a --link -- "$previous/packed-source" "$arm/packed-source"
for file in attention_backend.py attention_prefill_packed.py model-overlay.json moe_candidate.py \
            packed-overlay.sha256 probe_deepinfer_head32_quality.py run_xllm_aisbench.py seed_physical_ca.py; do
    cp -p -- "$previous/$file" "$arm/$file"
done
target="$arm/packed-source/deepinfer/ascend_910c/ops"
python3 -B ./stage_grouped_prefill_qli.py "$target/native_indexer.py" "$target/native_indexer.py.next" \
    --source-launcher "$previous/launch.sh" --destination-launcher "$arm/launch.sh"
mv -- "$target/native_indexer.py.next" "$target/native_indexer.py"
install -m 0644 -- grouped_prefill_qli.py "$target/grouped_prefill_qli.py"
bash -n "$arm/launch.sh"
sha256sum "$target/native_indexer.py" "$target/grouped_prefill_qli.py" "$arm/launch.sh" >shadow-overlay.sha256

export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$original" TASK18_DEEPINFER_VOTE_BUNDLE="$selected/bundle"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=262144
unset TASK18_DEEPINFER_SEED_RUN
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=262144
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=1200 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm" TASK18_DEEPINFER_SLOT_VOTE=1
export DEEPINFER_TASK18_QLI_GROUPING="$mode"
printf 'running-selected-cold256-with-grouped-qli-%s\n' "$mode" >"$mode.phase"
bash "$arm/launch.sh" "$model" "$pool" formal >launcher.log 2>&1
run=$(realpath -e "$(cat "$arm/active-run.path")")
printf '%s\n' "$run" >active-run.path
if [[ "$mode" == on ]]; then
    test -s "$run/aisbench/formal_262144_validated.json"
    test -s "$run/fixed-answer-262144.json"
    if grep -Fq '"event": "deepinfer-grouped-prefill-qli-shadow"' "$run/engine.log"; then
        printf 'Shadow comparison unexpectedly ran in the scored arm\n' >&2
        exit 1
    fi
    printf 'cold256-grouped-qli-candidate-receipt-ready\n' >"$mode.phase"
    exit 0
fi
grep -F '"event": "deepinfer-grouped-prefill-qli-shadow"' "$run/engine.log" >shadow-samples.jsonl
python3 -B - <<'PY'
import json
from collections import Counter
from pathlib import Path

rows = []
for line in Path('shadow-samples.jsonl').read_text().splitlines():
    start = line.index('{"event": "deepinfer-grouped-prefill-qli-shadow"')
    event, _ = json.JSONDecoder().raw_decode(line[start:])
    rows.append(event)
assert rows and all(event['raw_indices_equal'] for event in rows)
if Path('qualify.phase').exists():
    assert all(event['benchmark_phase'] == 'warmup' for event in rows)
print(json.dumps({'samples': len(rows), 'buckets': dict(Counter(event['bucket'] for event in rows)),
                  'ranks': sorted({event['rank'] for event in rows})}, indent=2))
PY
printf 'cold256-grouped-qli-shadow-verified\n' >shadow.phase
