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

printf 'validating-stalled-predecessor-and-pinned-model\n' >replay.phase
root=$(realpath -- "$2")
prior=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
test -s "$prior/stall-client-stop-request.txt"
test -s "$prior/replay.exit"
[[ $(cat "$prior/replay.exit") != 0 ]]
old_stage=$(realpath -- "$(cat "$prior/cold256-stage.path")")
old=$(realpath -- "$(cat "$old_stage/run.path")")
[[ "$old" == "$root"/xllm-a3-pr3011-run.* && ! -s "$old/aisbench/formal_262144_validated.json" ]]
test -z "$(docker ps -q --filter "name=task18-xllm-${old##*/}")"

template="$root/pr3011-cold-tier.Anrq2y"
runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
printf '%s\n' \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "$engine_sha  $template/xllm" \
    "408c675e35a3dfb236ea5e8e9cf2ea60480b463916f9bcc264bb7809e3b7d521  $template/deepseek_v41.py" \
    "f1f9dd416c159860c46d86fae74dd3a5c519500d16f0b11cd59199fd186802ec  $template/stage_triton_warmup_seed.py" \
    "3ccf434ca26175d3f9f6588431048f0b04eb775d52b465ea983aa65028aa9396  $template/runtime/runtime.sha256" \
    "c7b5b0a0561928e780ca7fb38bd6d1962583046f7e7a8326bc05740b494a413e  $template/run_xllm_aisbench.py" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" |
    tee retry-inputs.sha256 | sha256sum --check --strict --quiet
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd "$root" && sha256sum --check --strict --quiet workload.sha256)
for tier in 32 64; do
    retained=$(realpath -- "$(cat "$prior/cold$tier-run.path")")
    [[ "$retained" == "$root"/xllm-a3-pr3011-run.* ]]
    test -s "$retained/fixed-answer-$((tier * 1024)).json"
    test -s "$retained/aisbench/formal_$((tier * 1024))_validated.json"
    printf '%s\n' "$retained" >"cold$tier-run.path"
done

stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
mkdir "$stage/warmup" "$stage/formal" "$stage/runtime"
cp --reflink=auto --preserve=mode -- "$template/xllm" "$stage/warmup/xllm"
cp --reflink=auto --preserve=mode -- "$template/xllm" "$stage/formal/xllm"
cp -- "$template/run_xllm_aisbench.py" "$stage/warmup/run_xllm_aisbench.py"
cp -- "$template/run_xllm_aisbench.py" "$stage/run_xllm_aisbench.py"
cp -- "$template/stage_triton_warmup_seed.py" "$stage/"
awk -v engine="$engine_sha" '$2=="xllm" {$1=engine; print $1 "  " $2; next} {print}' \
    "$template/runtime/runtime.sha256" >"$stage/runtime/runtime.sha256"
python3 -B prepare_cold256_eager_cap256.py "$template/deepseek_v41.py" "$stage/deepseek_v41.py" >"$stage/eager-overlay.sha256"
sha256sum "$stage/deepseek_v41.py" >>"$stage/runtime/runtime.sha256"
printf '%s\n' "$stage" >cold256-stage.path
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py"
export TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0
unset TASK18_XLLM_PR3011_KV_HEADROOM TASK18_XLLM_PR3011_TRITON_SEED
lock="$root/log/cold32-benchmark.lock"
printf 'compiling-cold256-eager-cap256-warmup\n' >replay.phase
TASK18_XLLM_PR3011_RUN_STAGE="$stage/warmup" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/warmup/xllm" \
    TASK18_XLLM_PR3011_WARMUP_CLIENT="$stage/warmup/run_xllm_aisbench.py" \
    bash "$runner" "$model" "$pool" "$lock" 262144 >cold256-warmup.log 2>&1
warm=$(realpath -- "$(cat "$stage/warmup/run.path")")
[[ "$warm" == "$root"/xllm-a3-pr3011-run.* ]]
receipt="$warm/aisbench/warmup_262144_validated.json"
artifacts=$(python3 -B - "$receipt" <<'PY'
from pathlib import Path
import json, sys

s = json.loads(Path(sys.argv[1]).read_bytes())
r = s["request"]
assert (r["phase"],r["input_tokens"],r["successful"],r["output_tokens"],r["max_concurrency"]) == (
    "warmup",262144,16,1024,16
)
assert r["exact_actual_inputs_match_shared_dataset"] and s["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
files = s["changed_compile_artifacts"]
assert files or s["steady_activity_passed"]
print(len(files))
PY
)
if ((artifacts > 0)); then
    python3 -B "$stage/stage_triton_warmup_seed.py" seal "$warm" "$receipt" "$stage/runtime" "$stage/triton-seed" >"$stage/seed-receipt.json"
    export TASK18_XLLM_PR3011_TRITON_SEED="$stage"
fi

printf 'starting-cold256-eager-cap256-fresh-formal\n' >replay.phase
TASK18_XLLM_PR3011_RUN_STAGE="$stage/formal" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/formal/xllm" \
    bash "$runner" "$model" "$pool" "$lock" 262144 >cold256.log 2>&1
cp -- "$stage/formal/run.path" cold256-run.path
printf 'all-replayed-tiers-exited-successfully\n' >replay.phase
