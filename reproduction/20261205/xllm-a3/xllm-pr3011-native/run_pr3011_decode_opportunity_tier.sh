#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
original=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
engram=$(realpath -- "$7")
seed=$(realpath -- "$8")
profile=${9:-262144}
enabled=${10:-1}
[[ "$profile" =~ ^(32768|65536|131072|262144)$ && "$enabled" =~ ^(0|1)$ ]]
[[ "$stage" == "$root/pr3011-cold-tier."* && $(dirname -- "$original") == "$root" ]]
[[ "$engram" == "$root/"* && "$seed" == "$root/pr3011-cold-tier."* ]]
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
[[ $(sha256sum "$engram" | cut -d ' ' -f 1) == 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 ]]
[[ $(sha256sum deepseek_v41.py | cut -d ' ' -f 1) == 408c675e35a3dfb236ea5e8e9cf2ea60480b463916f9bcc264bb7809e3b7d521 ]]
engine_sha=$(python3 -B - <<'PY'
import json
from pathlib import Path
d = json.loads(Path("engine-build.json").read_bytes())
assert d["baseline_library_and_symbol_interface_reproduced"]
assert d["baseline_engine_sha256"] == "19105e29463a5cf698fc2b0e781b1fc27fa92e4cd9bc7ff36cbcd759f7e48cda"
print(d["candidate_engine_sha256"])
PY
)
runner="$root/run-pr3011-decode-opportunity-${stage##*.}.sh"
python3 -B prepare_pr3011_scheduler_runner.py "$original" "$runner"
bash -n "$runner"
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram" TASK18_XLLM_PR3011_TRITON_SEED="$seed"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py"
export TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm" TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha"
export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY="$enabled"
unset TASK18_XLLM_PR3011_KV_HEADROOM
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" "$profile"
