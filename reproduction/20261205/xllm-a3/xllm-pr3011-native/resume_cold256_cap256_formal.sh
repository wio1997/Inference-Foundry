#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
cd "$job"
exec {guard}>replay.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >replay.exit.next
    mv -f -- replay.exit.next replay.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'verifying-retained-cap256-warmup-and-active-engine\n' >replay.phase
root=$(realpath -- "$2")
prior=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
[[ $(cat "$prior/replay.exit") == 1 && $(cat "$prior/replay.phase") == compiling-cold256-eager-cap256-warmup ]]
grep -qF 'Seed source did not execute the expected binary' "$prior/replay.log"
prior_stage=$(realpath -- "$(cat "$prior/cold256-stage.path")")
warm=$(realpath -- "$(cat "$prior_stage/warmup/run.path")")
[[ "$prior_stage" == "$root"/pr3011-cold-tier.* && "$warm" == "$root"/xllm-a3-pr3011-run.* ]]
test ! -s "$prior_stage/formal/run.path"

engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
read -r warm_engine _ <"$warm/build.sha256"
[[ "$warm_engine" == "$engine_sha" && $(cat "$warm/scheduler-engine.sha256") == "$engine_sha" ]]
runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
receipt="$warm/aisbench/warmup_262144_validated.json"
printf '%s\n' \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "$engine_sha  $prior_stage/formal/xllm" \
    "95c142f921a30bc4d048382cef21bb4faaeea0ee16efa83859d3dff762cf43c3  $prior_stage/deepseek_v41.py" \
    "f1f9dd416c159860c46d86fae74dd3a5c519500d16f0b11cd59199fd186802ec  $prior_stage/stage_triton_warmup_seed.py" \
    "c7b5b0a0561928e780ca7fb38bd6d1962583046f7e7a8326bc05740b494a413e  $prior_stage/run_xllm_aisbench.py" \
    "03d5a7269503454c7da20dcee5370f6c1665e599e01ad7258ca110e0d448015a  $receipt" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" |
    tee recovery-inputs.sha256 | sha256sum --check --strict --quiet
for tier in 32 64; do
    retained=$(realpath -- "$(cat "$prior/cold$tier-run.path")")
    [[ "$retained" == "$root"/xllm-a3-pr3011-run.* ]]
    test -s "$retained/aisbench/formal_$((tier * 1024))_validated.json"
    test -s "$retained/fixed-answer-$((tier * 1024)).json"
    printf '%s\n' "$retained" >"cold$tier-run.path"
done

stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
mkdir "$stage/runtime"
cp --reflink=auto --preserve=mode -- "$prior_stage/formal/xllm" "$stage/xllm"
cp -- "$prior_stage/deepseek_v41.py" "$prior_stage/run_xllm_aisbench.py" "$prior_stage/stage_triton_warmup_seed.py" "$stage/"
awk -v engine="$engine_sha" '$2=="xllm" {$1=engine; print $1 "  " $2; next} {print}' \
    "$prior_stage/runtime/runtime.sha256" >"$stage/runtime/runtime.sha256"
printf '%s\n' "$stage" >cold256-stage.path
python3 -B "$stage/stage_triton_warmup_seed.py" seal "$warm" "$receipt" "$stage/runtime" "$stage/triton-seed" >"$stage/seed-receipt.json"

printf 'starting-cold256-cap256-from-retained-warmup\n' >replay.phase
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
TASK18_XLLM_PR3011_RUN_STAGE="$stage" TASK18_XLLM_PR3011_TRITON_SEED="$stage" \
    TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py" \
    TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm" TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" \
    TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0 TASK18_XLLM_PR3011_KV_HEADROOM=0 \
    bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 262144 >cold256.log 2>&1
cp -- "$stage/run.path" cold256-run.path
printf 'all-replayed-tiers-exited-successfully\n' >replay.phase
