#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
trace=$(realpath -e -- "$2")
predecessor=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
audit=$(realpath -e -- "$7")
receipt_tools=$(realpath -e -- "$8")
source_bundle=$9
engine_sha=${10}
manifest_sha=${11}
[[ "$engine_sha" =~ ^[0-9a-f]{64}$ && "$manifest_sha" =~ ^[0-9a-f]{64}$ ]]
recovery_seed=${12:-}
recovery_seed_sha=${13:-}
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

sha256sum --check --strict upload.sha256
[[ $(cat "$trace/trace.exit") == 0 ]]
read -r runner_sha runner <"$trace/trace-launcher.sha256"
[[ "$runner_sha" == 879cc2ecb81e1deba25f03d236ae5d519932027b798a76aea05e2a8d60aeab90 ]]
root=$(dirname -- "$runner")
seed="$root/pr3011-triton-seed.MbGYxJ"
seed_sha=7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917
if [[ -n "$recovery_seed" ]]; then
    seed=$(realpath -e -- "$recovery_seed")
    [[ "$recovery_seed_sha" =~ ^[0-9a-f]{64}$ ]]
    seed_sha=$recovery_seed_sha
    [[ $(awk '$2 == "xllm" {print $1}' "$seed/runtime/runtime.sha256") == "$engine_sha" ]]
fi
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
previous_run=$(realpath -e -- "$(cat "$trace/cold32-run.path")")
printf '%s\n' \
    "78a26aa522baf72fa3a8d616fd3b745937f085eedcea2bb5f3c8ebb68ef38f98  $job/known_hosts" \
    "$runner_sha  $runner" \
    "$seed_sha  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" \
    "82dc83f8e082a29b0cb705cfadaa899ee0a83ff2e6e5d668b780f2057f7b86fe  $previous_run/fixed-answer-32768.json" |
    sha256sum --check --strict
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

launcher=$(mktemp -- "$root/run-pr3011-cold32-dp-budget-pair.XXXXXX.sh")
python3 -B - "$runner" "$launcher" <<'PY'
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
body = source.read_text()
anchor = ' -e XLLM_COLD32_PREFILL_TRACE=1)'
assert body.count(anchor) == 1 and 'XLLM_COLOCATED_DP_PREFILL_BUDGET' not in body
body = body.replace(anchor, ' -e "XLLM_COLOCATED_DP_PREFILL_BUDGET=$TASK18_XLLM_COLD32_DP_BUDGET")')
destination.write_text(body)
PY
bash -n "$launcher"
sha256sum "$launcher" >pair-launcher.sha256

printf 'waiting-for-primary-deepinfer-cold64-prefill-vote-pair\n' >pair.phase
pid=$(cat "$predecessor/pair.pid")
deadline=$((SECONDS+21600))
until [[ -s "$predecessor/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$predecessor/pair.exit") == 0 ]] || exit 77

printf 'receiving-arm64-prefill-budget-engine\n' >pair.phase
peer=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -o "UserKnownHostsFile=$job/known_hosts")
printf -v rsh '%q ' "${peer[@]}"
bundle="$job/bundle"
mkdir -- "$bundle"
ionice -c 3 nice -n 16 rsync -a --partial --bwlimit=20M -e "$rsh" "$source_bundle/" "$bundle/"
printf '%s\n' "$manifest_sha  $bundle/SHA256SUMS" | sha256sum --check --strict
(cd -- "$bundle" && sha256sum --check --strict SHA256SUMS)
[[ $(cat "$bundle/build.exit") == 0 ]]
printf '%s\n' "$engine_sha  $bundle/xllm" | sha256sum --check --strict

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" TASK18_XLLM_PR3011_TRITON_SEED="$seed"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0 TASK18_XLLM_DEVICE_WAIT_SECONDS=2700

for cap in 1 0; do
    stage=$(mktemp -d -- "$root/pr3011-cold-tier.XXXXXX")
    cp --reflink=auto --preserve=mode -- "$bundle/xllm" "$stage/xllm"
    printf 'running-primary-cold32-prefill-budget-%s\n' "$cap" >pair.phase
    TASK18_XLLM_PR3011_RUN_STAGE="$stage" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm" \
    TASK18_XLLM_COLD32_DP_BUDGET="$cap" \
        bash "$launcher" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 >"arm-$cap.log" 2>&1
    run=$(realpath -e -- "$(cat "$stage/run.path")")
    printf '%s\n' "$run" >"arm-$cap.path"
    cmp -- "$previous_run/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
    marker='Colocated cold32 Prefill tokens per DP group: 8192'
    if [[ "$cap" == 1 ]]; then
        grep -qF "$marker" "$run/rank-0.log"
    else
        ! grep -qF "$marker" "$run/rank-0.log"
    fi
    python3 -B "$audit" "$run" --engine xllm --receipt-tools "$receipt_tools" \
        --reference-tools "$root/aisbench-tools" --profiles 32768 >"arm-$cap-sqlite.json.next"
    mv -- "arm-$cap-sqlite.json.next" "arm-$cap-sqlite.json"
done
printf 'primary-cold32-prefill-budget-both-arms-qualified\n' >pair.phase
