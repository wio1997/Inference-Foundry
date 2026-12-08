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
seed=$(realpath -- "$8")
previous=$(realpath -- "$9")
profile=${10:-131072}
capacity=${11:-512}
[[ "$capacity" == 512 || "$capacity" == 256 ]]
case "$profile" in
    131072) allocation='1.96 GiB' ;;
    262144) allocation='2.04 GiB' ;;
    *) exit 64 ;;
esac
[[ "$stage" == "$root/pr3011-cold-tier."* && $(dirname -- "$runner") == "$root" ]]
[[ "$engram" == "$root/"* && "$seed" == "$root/pr3011-cold-tier."* ]]
[[ "$previous" == "$root/pr3011-cold-tier."* && -s "$seed/triton-seed/seed-manifest.json" ]]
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
[[ $(cat "$previous/tier.exit") == 1 ]]
run=$(realpath -- "$(cat "$previous/run.path")")
[[ "$run" == "$root/xllm-a3-pr3011-run."* ]]
if [[ "$capacity" == 256 ]]; then
    grep -Fq "NPU out of memory. Tried to allocate 1000.00 MiB" "$run/rank-4.log"
    grep -Fq "mega_moe.py" "$run/rank-4.log"
else
    grep -Fq "NPU out of memory. Tried to allocate $allocation" "$run/rank-10.log"
fi
[[ $(sha256sum "$runner" | cut -d ' ' -f 1) == a32060fca716d888479c8a1772543ba4846552b1689a4ab95d26561209c62390 ]]
[[ $(sha256sum "$engram" | cut -d ' ' -f 1) == 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 ]]
python3 -B prepare_pr3011_bounded_mega_moe.py \
    "$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v41.py" deepseek_v41.py \
    --eager-rows "$capacity"
sha256sum deepseek_v41.py >candidate.sha256

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram" TASK18_XLLM_PR3011_TRITON_SEED="$seed"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py"
unset TASK18_XLLM_PR3011_KV_HEADROOM
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" "$profile"
