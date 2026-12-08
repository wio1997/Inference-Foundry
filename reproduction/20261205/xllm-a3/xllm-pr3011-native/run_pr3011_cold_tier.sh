#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
runner=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
overlay=$(realpath -- "$7")
input_tokens=${8:?Input token count required}
[[ "$input_tokens" =~ ^(32768|65536|131072|262144)$ ]]
[[ "$stage" == "$root/pr3011-cold-tier."* && $(dirname -- "$runner") == "$root" && "$overlay" == "$root/"* ]]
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
[[ $(sha256sum "$overlay" | cut -d ' ' -f 1) == 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 ]]
package="$root/reference-images/xllm-a3-pr3011"
engine=$(sha256sum "$package/package/xllm/xllm" | cut -d ' ' -f 1)
[[ "$engine" == 19105e29463a5cf698fc2b0e781b1fc27fa92e4cd9bc7ff36cbcd759f7e48cda ]]

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$overlay"
unset TASK18_XLLM_PR3011_TRITON_SEED TASK18_XLLM_PR3011_WARMUP_CLIENT
lock="$root/log/cold32-benchmark.lock"
[[ -s warmup/run_xllm_aisbench.py ]]
mkdir formal
printf 'compiling-in-cold-warmup\n' >tier.phase
TASK18_XLLM_PR3011_RUN_STAGE="$stage/warmup" \
TASK18_XLLM_PR3011_WARMUP_CLIENT="$stage/warmup/run_xllm_aisbench.py" \
  bash "$runner" "$model" "$pool" "$lock" "$input_tokens"

source_run=$(realpath -- "$(cat warmup/run.path)")
[[ "$source_run" == "$root/xllm-a3-pr3011-run."* ]]
[[ $(cat "$source_run/engram-eager-gate-overlay.sha256") == "$(sha256sum "$overlay" | cut -d ' ' -f 1)" ]]
read -r measured_engine _ <"$source_run/build.sha256"
[[ "$measured_engine" == "$engine" ]]
initial="$source_run/aisbench/warmup_${input_tokens}_validated.json"
printf 'validating-compile-artifacts\n' >tier.phase
artifacts=$(python3 -B - "$source_run/aisbench/measurement_scope.json" "$initial" "$input_tokens" <<'PY'
import json
from pathlib import Path
import sys

scope, receipt = (json.loads(Path(path).read_bytes()) for path in sys.argv[1:3])
assert scope['warmup_only'] and scope['runtime_profile'] == 'pr3011'
req = receipt['request']
assert req['exact_actual_inputs_match_shared_dataset']
assert (req['phase'], req['input_tokens'], req['successful'], req['output_tokens'], req['max_concurrency']) == (
    'warmup', int(sys.argv[3]), 16, 1024, 16,
)
assert receipt['xllm_counters']['zero_prefix_hits_with_expected_admissions']
files = receipt['changed_compile_artifacts']
assert files or receipt['steady_activity_passed'], 'Compile activity had no artifacts to seed'
print(len(files))
PY
)
if ((artifacts > 0)); then
  mkdir runtime
  {
    printf '%s  xllm\n' "$engine"
    sha256sum "$package/package-files.sha256" "$overlay" \
      "${TASK18_XLLM_PR3011_MC2_LAUNCHER:-$root/launch_xllm_pr2844_ranks.sh}"
  } >runtime/runtime.sha256
  python3 -B stage_triton_warmup_seed.py seal "$source_run" "$initial" runtime triton-seed >seed-receipt.json.next
  mv -- seed-receipt.json.next seed-receipt.json
  export TASK18_XLLM_PR3011_TRITON_SEED="$stage"
fi

printf 'starting-fresh-cold-campaign\n' >tier.phase
TASK18_XLLM_PR3011_RUN_STAGE="$stage/formal" bash "$runner" "$model" "$pool" "$lock" "$input_tokens"
