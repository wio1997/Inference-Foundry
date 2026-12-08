#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
cd -- "$job"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'validating-queue-inputs\n' >pair.phase
root=$(realpath -- "$2")
replays=$(realpath -- "$3")
preceding=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
executor=$(realpath -- "$8")
receipt_tools=$(realpath -- "$9")

printf 'waiting-deepinfer-pacing-after-current-xllm-tiers\n' >pair.phase
predecessor=$(cat "$preceding/pacing.pid")
deadline=$((SECONDS+46800))
until [[ -s "$preceding/pacing.exit" ]]; do
    kill -0 "$predecessor" || [[ -s "$preceding/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$replays/replay.exit") == 0 && $(cat "$preceding/pacing.exit") == 0 ]]

printf 'verifying-matched-cold32-inputs\n' >pair.phase
runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engine="$root/pr3011-cold-tier.Anrq2y/xllm"
seed="$root/pr3011-triton-seed.MbGYxJ"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
printf '%s\n' \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "$engine_sha  $engine" \
    "7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" |
    sha256sum --check --strict --quiet
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)
original=$(realpath -- "$(cat "$replays/cold32-run.path")")
[[ "$original" == "$root"/xllm-a3-pr3011-run.* && -s "$original/fixed-answer-32768.json" ]]

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha"
export TASK18_XLLM_PR3011_TRITON_SEED="$seed" TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
for option in 0 1; do
    arm=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
    cp --reflink=auto --preserve=mode -- "$engine" "$arm/xllm"
    printf '%s\n' "$arm" >"option-$option-stage.path"
    printf 'running-cold32-decode-opportunity-%s\n' "$option" >pair.phase
    TASK18_XLLM_PR3011_RUN_STAGE="$arm" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$arm/xllm" \
        TASK18_XLLM_PR3011_DECODE_OPPORTUNITY="$option" \
        bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 \
        >"option-$option.log" 2>&1
    run=$(realpath -- "$(cat "$arm/run.path")")
    [[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
    [[ $(cat "$run/exclusive-decode-opportunity.txt") == "$option" ]]
    printf '%s\n' "$run" >"option-$option-run.path"
    python3 -B "$executor" "$run" --engine xllm --profiles 32768 \
        --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" \
        >"option-$option-sqlite.json.next"
    mv -- "option-$option-sqlite.json.next" "option-$option-sqlite.json"
done
printf 'both-cold32-decode-opportunity-arms-complete\n' >pair.phase
