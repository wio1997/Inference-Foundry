#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
predecessor=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
audit=$(realpath -e -- "$7")
receipt_tools=$(realpath -e -- "$8")
cd -- "$job"
exec {guard}>repeat.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >repeat.exit.next
    mv -f -- repeat.exit.next repeat.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
[[ $(cat "$reference/pair.exit") == 0 ]]
original=$(realpath -e -- "$(cat "$reference/option-0-run.path")")
root=$(dirname -- "$original")
runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engine="$root/pr3011-cold-tier.Anrq2y/xllm"
seed="$root/pr3011-triton-seed.MbGYxJ"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
printf '%s\n' \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "$engine_sha  $engine" \
    "7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" \
    "1dd96a3852b53398cf15fd48b5be463a0a922e2bee3b9642d97286e41dbb9b1b  $reference/option-0-sqlite.json" \
    "82dc83f8e082a29b0cb705cfadaa899ee0a83ff2e6e5d668b780f2057f7b86fe  $original/fixed-answer-32768.json" |
    sha256sum --check --strict
(cd -- "$root" && sha256sum --check --quiet --strict workload.sha256)
(cd -- "$model" && sha256sum --check --quiet --strict "$root/model-controls.sha256")

printf 'waiting-for-deepinfer-cold64-slot-vote-pair\n' >repeat.phase
pid=$(cat "$predecessor/pair.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$predecessor/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$predecessor/pair.exit") == 0 ]] || exit 77

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha"
export TASK18_XLLM_PR3011_TRITON_SEED="$seed" TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0
arm=$(mktemp -d -- "$root/pr3011-cold-tier.XXXXXX")
cp --reflink=auto --preserve=mode -- "$engine" "$arm/xllm"
printf '%s\n' "$arm" >arm.path
printf 'running-primary-cold32-qualified-engine-repeat\n' >repeat.phase
TASK18_XLLM_PR3011_RUN_STAGE="$arm" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$arm/xllm" \
    bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 >serving.log 2>&1
run=$(realpath -- "$(cat "$arm/run.path")")
[[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(cat "$run/exclusive-decode-opportunity.txt") == 0 ]]
cmp -- "$original/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
printf '%s\n' "$run" >repeat-run.path
python3 -B "$audit" "$run" --engine xllm --profiles 32768 \
    --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" >repeat-sqlite.json.next
mv -f -- repeat-sqlite.json.next repeat-sqlite.json
printf 'primary-cold32-qualified-engine-repeat-complete\n' >repeat.phase
