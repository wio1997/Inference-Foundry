#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
parent=$(realpath -- "$3")
probe=$(realpath -- "$4")
original=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
engram=$(realpath -- "$9")
[[ "$stage" == "$root/pr3011-cold-tier."* && "$parent" == "$root/pr3011-cold-tier."* ]]
[[ "$engram" == "$root/"* && $(dirname -- "$original") == "$root" ]]
[[ $(cat "$parent/queue.exit") == 1 && $(cat "$probe/probe.exit") == 0 ]]
cd "$stage"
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
run=$(realpath -- "$(cat "$parent/run.path")")
[[ "$run" == "$root/xllm-a3-pr3011-run."* ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$run/container.id")" 2>/dev/null || true) != true ]]
[[ $(sha256sum deepseek_v41.py | cut -d ' ' -f 1) == 95c142f921a30bc4d048382cef21bb4faaeea0ee16efa83859d3dff762cf43c3 ]]
[[ $(sha256sum "$engram" | cut -d ' ' -f 1) == 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 ]]

python3 -B prepare_swa_runtime_table.py "$probe/original" runtime_table
cmp "$probe/runtime_table/prefill_swa.py" runtime_table/prefill_swa.py
cmp "$probe/runtime_table/private_swa.py" runtime_table/private_swa.py
python3 -B seal_completed_triton_cache.py "$run" runtime triton-seed >seed-receipt.json
runner="$root/run-pr3011-fresh-swa-${stage##*.}.sh"
python3 -B prepare_pr3011_swa_runner.py "$original" "$runner"
bash -n "$runner"

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram" TASK18_XLLM_PR3011_TRITON_SEED="$stage"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py"
unset TASK18_XLLM_PR3011_KV_HEADROOM
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 131072
