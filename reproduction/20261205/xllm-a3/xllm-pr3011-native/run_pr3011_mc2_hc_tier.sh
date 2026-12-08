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
mc2_oom_stage=${9:-}
replay_oom_stage=${10:-}
profile=${11:-262144}
[[ "$profile" == 131072 || "$profile" == 262144 ]]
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
dispatch_model="$failed/deepseek_v4.py"
if [[ -n "$mc2_oom_stage" ]]; then
    mc2_oom_stage=$(realpath -- "$mc2_oom_stage")
    [[ "$mc2_oom_stage" == "$root/pr3011-cold-tier."* && $(cat "$mc2_oom_stage/tier.exit") == 1 ]]
    mc2_oom_run=$(realpath -- "$(cat "$mc2_oom_stage/run.path")")
    [[ "$mc2_oom_run" == "$root/xllm-a3-pr3011-run."* ]]
    grep -Fq 'NPU out of memory. Tried to allocate 738.00 MiB' "$mc2_oom_run/rank-8.log"
    grep -Fq '_dispatch_experts' "$mc2_oom_run/rank-8.log"
    [[ $(cat "$mc2_oom_run/hc-post-overlay.sha256") == 85baa41d0cbc4960840f692540d847f3f615901b9822af030e03392c5172b8fc ]]
    dispatch_model="$stage/deepseek_v4.py"
    python3 -B prepare_pr3011_mc2_prefill_tiles.py \
        "$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v4.py" "$dispatch_model" --tile-rows 256
fi
runner="$root/run-pr3011-hc-${stage##*.}.sh"
pre_args=()
if [[ -n "$replay_oom_stage" ]]; then
    replay_oom_stage=$(realpath -- "$replay_oom_stage")
    [[ "$replay_oom_stage" == "$root/pr3011-cold-tier."* && $(cat "$replay_oom_stage/tier.exit") == 1 ]]
    replay_oom_run=$(realpath -- "$(cat "$replay_oom_stage/run.path")")
    [[ "$replay_oom_run" == "$root/xllm-a3-pr3011-run."* ]]
    grep -Fq 'NPU out of memory. Tried to allocate 1.88 GiB' "$replay_oom_run/rank-4.log"
    grep -Fq 'prepare_decoder_replay_kv' "$replay_oom_run/rank-4.log"
    [[ $(cat "$replay_oom_run/mc2-prefill-model.sha256") == d531c567748a24c7402bf6555f9e80f08e206ebc10171a368c5ac459b364cf79 ]]
    pre_args+=(--replay-pre-tiles)
fi
python3 -B prepare_pr3011_hc_post_reuse.py \
    "$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v41.py" \
    "$failed/run_xllm_cann93_bench.sh" "$stage/deepseek_v41.py" "$runner" "${pre_args[@]}"
bash -n "$runner"
sha256sum "$stage/deepseek_v41.py" "$runner" "$dispatch_model" >candidate.sha256

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram" TASK18_XLLM_PR3011_TRITON_SEED="$seed"
export TASK18_XLLM_PR3011_MC2_LAUNCHER="$stage/launch_mc2_ranks.sh"
export TASK18_XLLM_PR3011_MC2_PREFILL_MODEL="$dispatch_model"
export TASK18_XLLM_PR3011_HC_POST_OVERLAY="$stage/deepseek_v41.py"
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" "$profile"
