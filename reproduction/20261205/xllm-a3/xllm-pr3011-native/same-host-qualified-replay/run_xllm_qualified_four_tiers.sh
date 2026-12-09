#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -e -- "$1")
model=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
preceding=$(realpath -e -- "$4")
mode=${5:-preflight}
[[ "$mode" == preflight || "$mode" == run ]]
cd -- "$root"
(cd -- "$model" && sha256sum --strict --quiet -c "$root/model-controls.sha256")
sha256sum --strict --quiet -c workload.sha256
awk -F '\t' '{print $2 "  datasets-verified/" $1}' log/datasets-verified.tsv | sha256sum --strict --quiet -c -
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
sha256sum --strict --quiet -c replay-assets.sha256
pkg=reference-images/xllm-a3-pr3011
(cd "$pkg/package" && sha256sum --strict --quiet -c ../package-files.sha256)

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_XLLM_DEVICE_WAIT_SECONDS=2700
export TASK18_LEGACY_NPU_LOCK_DIR=${TASK18_LEGACY_NPU_LOCK_DIR:-}
export TASK18_MAX_IDLE_HBM_MIB=${TASK18_MAX_IDLE_HBM_MIB:-16384}
touch -- log/cold32-benchmark.lock

if [[ "$mode" == run ]]; then
    exec {guard}>four-tiers.lock
    flock -n "$guard"
    finish() {
        local code=$?
        printf '%s\n' "$code" >four-tiers.exit.next
        mv -f -- four-tiers.exit.next four-tiers.exit
    }
    trap finish EXIT
    trap 'exit 143' TERM
    [[ $(cat "$preceding/vllm-reference.exit") == 0 ]]
fi

for profile in 32768 65536 131072 262144; do
    source_stage="$root/replay/$profile"
    runner="$root/run-replay-$profile.sh"
    bash -n "$runner"
    [[ -x "$source_stage/xllm" && -s "$source_stage/run_xllm_aisbench.py" ]]
    [[ -s "$source_stage/deepseek_v41.py" && -s "$source_stage/deepseek_v41_engram.py" ]]
    if [[ "$mode" == preflight ]]; then
        scratch=$(mktemp -d -- "$root/log/seed-preflight-$profile.XXXXXX")
        python3 -B "$source_stage/stage_triton_warmup_seed.py" apply \
            "$source_stage/triton-seed" "$source_stage/runtime" "$scratch" \
            --image "$image" --indexer int8 >"$scratch/receipt.json"
        continue
    fi
    stage=$(mktemp -d -- "$root/pr3011-cold-tier.XXXXXX")
    cp --reflink=auto -a -- "$source_stage/xllm" "$source_stage/run_xllm_aisbench.py" "$stage/"
    if [[ "$profile" == 131072 ]]; then
        cp -a -- "$source_stage/executor.py" "$source_stage/runtime_table" "$stage/"
    fi
    (
        export TASK18_XLLM_PR3011_RUN_STAGE="$stage"
        export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$source_stage/deepseek_v41_engram.py"
        export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$source_stage/deepseek_v41.py"
        export TASK18_XLLM_PR3011_TRITON_SEED="$source_stage"
        export TASK18_XLLM_PR3011_KV_HEADROOM=1 TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0
        if [[ "$profile" == 32768 ]]; then
            export TASK18_XLLM_PR3011_KV_HEADROOM=0
        elif [[ "$profile" == 262144 ]]; then
            export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=1
        fi
        if [[ "$profile" != 131072 ]]; then
            export TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm"
            TASK18_XLLM_PR3011_SCHEDULER_SHA=$(sha256sum "$stage/xllm" | cut -d ' ' -f1)
            export TASK18_XLLM_PR3011_SCHEDULER_SHA
        fi
        printf '%s\n' "$stage" >"stage-$profile.path"
        bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" "$profile" >"score-$profile.log" 2>&1
    )
    run=$(realpath -e -- "$(cat "$stage/run.path")")
    cmp -- "$source_stage/fixed-answer.json" "$run/fixed-answer-$profile.json"
    python3 -B "$root/verify_xllm_replay_result.py" "$source_stage" "$run" "$profile" >"replay-qualified-$profile.json.next"
    mv -- "replay-qualified-$profile.json.next" "replay-qualified-$profile.json"
done
