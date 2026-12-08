#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
runner=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
engram=$(realpath -- "$7")
previous=$(realpath -- "$8")
[[ "$stage" == "$root/pr3011-cold-tier."* && "$previous" == "$root/pr3011-cold-tier."* ]]
[[ $(dirname -- "$runner") == "$root" && "$engram" == "$root/"* ]]
[[ -s "$previous/triton-seed/seed-manifest.json" && $(cat "$previous/tier.exit") == 1 ]]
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
cmp -- run_xllm_cann93_bench.sh "$runner"
cmp -- launch_mc2_ranks.sh "$previous/launch_mc2_ranks.sh"
[[ $(sha256sum "$engram" | cut -d ' ' -f 1) == 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 ]]
python3 -B prepare_pr3011_mc2_prefill_tiles.py \
    "$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v4.py" deepseek_v4.py

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram" TASK18_XLLM_PR3011_TRITON_SEED="$previous"
export TASK18_XLLM_PR3011_MC2_LAUNCHER="$stage/launch_mc2_ranks.sh" TASK18_XLLM_PR3011_MC2_PREFILL_MODEL="$stage/deepseek_v4.py"
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 262144
