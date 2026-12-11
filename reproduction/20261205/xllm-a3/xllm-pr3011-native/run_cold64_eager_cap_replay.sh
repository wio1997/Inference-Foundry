#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -e "$1")
stage=$(realpath -e "$2")
runner=$(realpath -e "$3")
model=$(realpath -e "$4")
pool=$(realpath -e "$5")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$6")
engram=$(realpath -e "$7")
source_run=${8:-}
kv_bytes=${9:-6442450944}
[[ "$kv_bytes" == 6442450944 || "$kv_bytes" == 5905580032 ]]
eager_rows=${10:-2048}
[[ "$eager_rows" == 2048 || "$eager_rows" == 1024 ]]
[[ "$stage" == "$root/pr3011-cold-tier."* && $(dirname "$runner") == "$root" ]]
[[ "$engram" == "$root/"* && -d "$root/datasets-verified" ]]
cd "$stage"
exec {guard}>tier.lock
flock -n "$guard"
[[ ! -e tier.exit && ! -e run.path ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >tier.exit.next
    mv -- tier.exit.next tier.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet inputs.sha256
cmp -- "$runner" run_xllm_cann93_bench.sh
package="$root/reference-images/xllm-a3-pr3011/package"
[[ $(sha256sum "$package/xllm/xllm" | cut -d' ' -f1) == 19105e29463a5cf698fc2b0e781b1fc27fa92e4cd9bc7ff36cbcd759f7e48cda ]]
[[ $(sha256sum "$model/quant_model_weights.safetensors.index.json" | cut -d' ' -f1) == c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2 ]]
[[ $(sha256sum "$engram" | cut -d' ' -f1) == 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 ]]
python3 -B prepare_pr3011_eager_mega_moe.py "$package/xllm/python/models/deepseek_v41.py" deepseek_v41.py
[[ $(sha256sum deepseek_v41.py | cut -d' ' -f1) == 621532fa99dbc5cf139023361f55cc11d27b42319a2cd34b10dfb106872d282b ]]
if [[ "$eager_rows" == 1024 ]]; then
    python3 -B reduce_eager_megamoe_cap.py deepseek_v41.py
fi

unset TASK18_XLLM_PR3011_TRITON_SEED TASK18_XLLM_PR3011_KV_HEADROOM
if [[ -n "$source_run" ]]; then
    source_run=$(realpath -e "$source_run")
    [[ "$source_run" == "$root/xllm-a3-pr3011-run."* && -s "$source_run/container.id" ]]
    [[ $(docker inspect --format '{{.State.Running}}' "$(cat "$source_run/container.id")" 2>/dev/null || true) != true ]]
    initial="$source_run/aisbench/compile_flagged_attempts/warmup_65536_try1/warmup_65536_validated.json"
    mkdir runtime
    {
        printf '%s  xllm\n' 19105e29463a5cf698fc2b0e781b1fc27fa92e4cd9bc7ff36cbcd759f7e48cda
        sha256sum "$root/reference-images/xllm-a3-pr3011/package-files.sha256" "$engram" \
                  "$root/launch_xllm_pr2844_ranks.sh" deepseek_v41.py
    } >runtime/runtime.sha256
    python3 -B stage_triton_warmup_seed.py seal "$source_run" "$initial" runtime triton-seed >seed-receipt.json.next
    mv -- seed-receipt.json.next seed-receipt.json
    export TASK18_XLLM_PR3011_TRITON_SEED="$stage"
fi
if [[ "$kv_bytes" == 5905580032 ]]; then
    export TASK18_XLLM_PR3011_KV_HEADROOM=1
fi
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_XLLM_DEVICE_WAIT_SECONDS=900
export TASK18_XLLM_PR3011_RUN_STAGE="$stage" TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py"
printf 'cold64-cap%s-kv-%s\n' "$eager_rows" "$kv_bytes" >tier.phase
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 65536
printf 'complete\n' >tier.phase
