#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
previous=$(realpath -- "$2")
stage=$(realpath -- "$3")
runner=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
engram=$(realpath -- "$8")
[[ "$previous" == "$root"/pr3011-cold-tier.* && "$stage" == "$root"/pr3011-cold-tier.* ]]
[[ "$(dirname -- "$runner")" == "$root" && "$engram" == "$root/"* ]]
[[ $(cat "$previous/tier.exit") == 1 ]]
run=$(realpath -- "$(cat "$previous/run.path")")
[[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$run/container.id")" 2>/dev/null || true) != true ]]
grep -Fq 'kv_cache_budget=5905580032' "$runner"
grep -Fq 'XLLM_MAX_CACHE_SIZE=$kv_cache_budget' "$runner"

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
(
    cd -- "$previous"
    sha256sum --check --quiet inputs.sha256
)
cp -a --reflink=auto "$previous"/{deepseek_v41.py,run_xllm_aisbench.py,stage_triton_warmup_seed.py,runtime,runtime_table,triton-seed} "$stage/"
(
    cd runtime_table
    sha256sum --check --strict "$run/swa-runtime-table.sha256"
)
[[ $(sha256sum "$engram" | cut -d ' ' -f 1) == "$(cat "$run/engram-eager-gate-overlay.sha256")" ]]
sha256sum "$runner" "$engram" triton-seed/seed-manifest.json >replay-inputs.sha256

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram" TASK18_XLLM_PR3011_TRITON_SEED="$stage"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py" TASK18_XLLM_PR3011_KV_HEADROOM=1
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 131072
