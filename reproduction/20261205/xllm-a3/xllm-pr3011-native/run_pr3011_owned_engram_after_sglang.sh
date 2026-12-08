#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
failed=$(realpath -- "$3")
previous_sglang=$(realpath -- "$4")
runner=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
engram=$(realpath -- "$9")
[[ "$stage" == "$root"/pr3011-cold-tier.* && "$failed" == "$root"/pr3011-cold-tier.* ]]
[[ $(cat "$failed/tier.exit") == 1 && "$(dirname -- "$runner")" == "$root" && "$engram" == "$root/"* ]]

cd -- "$stage"
exec {guard}>tier.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >tier.exit.next
    mv -- tier.exit.next tier.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet inputs.sha256
python3 -B - cpu-probe.jsonl <<'PY'
import json
from pathlib import Path
import sys

cases = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert len(cases) == 8 and all(row["exact"] for row in cases)
assert sum(row["reused"] for row in cases) == 3
PY
failed_run=$(realpath -- "$(cat "$failed/run.path")")
[[ "$failed_run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$failed_run/container.id")" 2>/dev/null || true) != true ]]
grep -qF 'NPU out of memory. Tried to allocate 1.25 GiB' "$failed_run/rank-0.log"
grep -qF 'deepseek_v41_engram.py(764): forward' "$failed_run/rank-0.log"

pid=$(cat "$previous_sglang/queue.pid")
deadline=$((SECONDS + 7200))
printf 'waiting-sglang-prefill-interval-control\n' >tier.phase
until [[ -s "$previous_sglang/queue.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
cp -a --reflink=auto "$failed"/{run_xllm_aisbench.py,stage_triton_warmup_seed.py,runtime,runtime_table,triton-seed} "$stage/"
(
    cd runtime_table
    sha256sum --check --strict "$failed_run/swa-runtime-table.sha256"
)
capture="$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/aux_hidden_capture.py"
python3 -B prepare_pr3011_owned_engram.py "$failed/deepseek_v41.py" "$engram" "$capture" "$stage"
sha256sum "$runner" deepseek_v41.py deepseek_v41_engram.py triton-seed/seed-manifest.json >replay-inputs.sha256

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$stage/deepseek_v41_engram.py" TASK18_XLLM_PR3011_TRITON_SEED="$stage"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py" TASK18_XLLM_PR3011_KV_HEADROOM=1
printf 'starting-owned-engram-cold128\n' >tier.phase
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 131072
