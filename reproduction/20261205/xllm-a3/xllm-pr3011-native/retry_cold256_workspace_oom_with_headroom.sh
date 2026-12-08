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

printf 'validating-cold256-workspace-oom\n' >replay.phase
root=$(realpath -- "$2")
prior=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
[[ $(cat "$prior/replay.exit") == 1 && $(cat "$prior/replay.phase") == starting-same-host-xllm-cold256 ]]
seed="$root/pr3011-cold-tier.Anrq2y"
old=$(realpath -- "$(cat "$seed/run.path")")
[[ "$old" == "$root"/xllm-a3-pr3011-run.* ]]
[[ ! -e "$old/aisbench/formal_262144_validated.json" ]]
[[ -z "$(docker ps -aq --filter "name=task18-xllm-${old##*/}")" ]]
grep -qF 'NPU out of memory. Tried to allocate 1000.00 MiB' "$old/rank-10.log"
grep -qF '/ops/mc2/mega_moe/mega_moe.py' "$old/rank-10.log"
python3 -B - "$old/aisbench/ownership.jsonl" <<'PY'
from pathlib import Path
import json, sys

lines = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line]
assert lines and all(row["foreign_processes"] == 0 for row in lines)
assert lines[-1]["task_pids"] == 15
PY

runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
printf '%s\n' \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "$engine_sha  $seed/xllm" \
    "408c675e35a3dfb236ea5e8e9cf2ea60480b463916f9bcc264bb7809e3b7d521  $seed/deepseek_v41.py" \
    "c7b5b0a0561928e780ca7fb38bd6d1962583046f7e7a8326bc05740b494a413e  $seed/run_xllm_aisbench.py" \
    "561cb43b581d47970e7d231ac3a285d1ec8027fe4d2f6c1e8c6b8e4a2e3baf23  $seed/triton-seed/seed-manifest.json" \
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
cp --reflink=auto --preserve=mode -- "$seed/xllm" "$seed/run_xllm_aisbench.py" "$stage/"
printf '%s\n' "$stage" >cold256-stage.path
printf 'starting-cold256-megamoE-workspace-headroom\n' >replay.phase
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
TASK18_XLLM_PR3011_RUN_STAGE="$stage" TASK18_XLLM_PR3011_TRITON_SEED="$seed" \
    TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$seed/deepseek_v41.py" \
    TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm" TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" \
    TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0 TASK18_XLLM_PR3011_KV_HEADROOM=1 \
    bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 262144 >cold256.log 2>&1
cp -- "$stage/run.path" cold256-run.path
printf 'all-replayed-tiers-exited-successfully\n' >replay.phase
