#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
failed=$(realpath -- "$3")
seed=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
engram=$(realpath -- "$8")
[[ "$stage" == "$root/pr3011-cold-tier."* && "$failed" == "$root/pr3011-cold-tier."* ]]
[[ "$seed" == "$root/pr3011-cold-tier."* && "$engram" == "$root/"* ]]
[[ $(cat "$failed/tier.exit") == 1 && -s "$seed/triton-seed/seed-manifest.json" ]]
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
failed_run=$(realpath -- "$(cat "$failed/run.path")")
[[ "$failed_run" == "$root/xllm-a3-pr3011-run."* ]]
grep -Fq 'NPU out of memory. Tried to allocate 1.25 GiB' "$failed_run/rank-4.log"
grep -Fq 'deepseek_v41.py(1138): forward' "$failed_run/rank-4.log"
[[ $(sha256sum "$engram" | cut -d ' ' -f 1) == 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 ]]
[[ $(sha256sum "$failed/deepseek_v4.py" | cut -d ' ' -f 1) == 72c445a4eceaaaa0c1d617385d0988e5425a456433e7a76a10a6eff1672096b4 ]]
runner="$root/run-pr3011-hc-${stage##*.}.sh"
python3 -B prepare_pr3011_hc_post_reuse.py \
    "$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v41.py" \
    "$failed/run_xllm_cann93_bench.sh" "$stage/deepseek_v41.py" "$runner"
bash -n "$runner"
sha256sum "$stage/deepseek_v41.py" "$runner" >candidate.sha256

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram" TASK18_XLLM_PR3011_TRITON_SEED="$seed"
export TASK18_XLLM_PR3011_MC2_LAUNCHER="$stage/launch_mc2_ranks.sh"
export TASK18_XLLM_PR3011_MC2_PREFILL_MODEL="$failed/deepseek_v4.py"
export TASK18_XLLM_PR3011_HC_POST_OVERLAY="$stage/deepseek_v41.py"
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 262144
