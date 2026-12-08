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

printf 'validating-terminated-startup-and-retained-seeds\n' >replay.phase
root=$(realpath -- "$2")
prior=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
[[ $(cat "$prior/replay.exit") == 76 ]]
old_stage=$(realpath -- "$(cat "$prior/cold64-stage.path")")
old_run=$(realpath -- "$(cat "$old_stage/formal/run.path")")
[[ "$old_stage" == "$root"/pr3011-cold-tier.* && "$old_run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(cat "$old_stage/tier.exit") == 76 && ! -e "$old_run/smoke-passed" ]]
grep -qF 'Create fast tokenizer.' "$old_run/rank-0.log"
grep -qF 'Segmentation fault' "$old_run/docker.log"
test ! -s "$old_run/aisbench/formal_65536_validated.json"
test "$(docker ps -aq --filter "name=task18-xllm-${old_run##*/}" | wc -l)" -eq 0

runner64="$root/run-pr3011-replay-eager-mega-65536.sh"
runner256="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
stage256="$root/pr3011-cold-tier.Anrq2y"
engine256=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
print_inputs() {
    printf '%s\n' \
        "b22809c5285453f09b516f6c5cf510303e3cf168ff53680fa78bf1de19833f7b  $runner64" \
        "621532fa99dbc5cf139023361f55cc11d27b42319a2cd34b10dfb106872d282b  $old_stage/deepseek_v41.py" \
        "7d35e37de250a9ba0f4297c02803a86358e702cc1d7521ad36edf2186b0900c8  $old_stage/triton-seed/seed-manifest.json" \
        "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner256" \
        "$engine256  $stage256/xllm" \
        "408c675e35a3dfb236ea5e8e9cf2ea60480b463916f9bcc264bb7809e3b7d521  $stage256/deepseek_v41.py" \
        "561cb43b581d47970e7d231ac3a285d1ec8027fe4d2f6c1e8c6b8e4a2e3baf23  $stage256/triton-seed/seed-manifest.json" \
        "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram"
}
print_inputs | tee recovered-inputs.sha256 | sha256sum --check --strict --quiet
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd "$root" && sha256sum --check --strict --quiet workload.sha256)
test ! -e "$stage256/run.path"
retained32=$(realpath -- "$(cat "$prior/cold32-run.path")")
[[ "$retained32" == "$root"/xllm-a3-pr3011-run.* ]]
test -s "$retained32/fixed-answer-32768.json" && test -s "$retained32/aisbench/formal_32768_validated.json"
printf '%s\n' "$retained32" >cold32-run.path

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
lock="$root/log/cold32-benchmark.lock"
stage64=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
printf '%s\n' "$stage64" >cold64-stage.path
printf 'resuming-cold64-from-retained-compile-seed\n' >replay.phase
TASK18_XLLM_PR3011_RUN_STAGE="$stage64" TASK18_XLLM_PR3011_TRITON_SEED="$old_stage" \
    TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$old_stage/deepseek_v41.py" \
    bash "$runner64" "$model" "$pool" "$lock" 65536 >cold64.log 2>&1
cp -- "$stage64/run.path" cold64-run.path

printf 'starting-same-host-xllm-cold256\n' >replay.phase
TASK18_XLLM_PR3011_RUN_STAGE="$stage256" TASK18_XLLM_PR3011_TRITON_SEED="$stage256" \
    TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage256/deepseek_v41.py" \
    TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage256/xllm" TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine256" \
    TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0 \
    bash "$runner256" "$model" "$pool" "$lock" 262144 >cold256.log 2>&1
cp -- "$stage256/run.path" cold256-run.path
printf 'all-replayed-tiers-exited-successfully\n' >replay.phase
