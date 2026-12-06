#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
[[ $(cat standby-preflight.exit) == 0 ]]
[[ $(cat log/data-contract.exit) == 0 && $(wc -l <log/datasets-verified.tsv) == 8 ]]
trial=$(cat candidate.path)
model=$(cat model.path)
pool=$(cat pool.path)
legacy=$(cat legacy.path)
[[ "$trial" == "$root/log/v41-acl-candidate.standby."* && $(cat "$trial/build.exit") == 0 ]]
[[ -d "$model" && -d "$pool" && -d "$legacy" ]]
exec {guard}>log/standby-formal.lock
flock -n "$guard"

pkg=$(cat "$trial/package-ready.txt")
ionice -c 3 nice -n 15 python3 stage_xllm_standby_package.py scan "$pkg" >package-at-launch.json
cmp --quiet primary-package.json package-at-launch.json
export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_ACL_TRIAL_STAGE="$trial" TASK18_XLLM_LOCAL_ACL_BENCH=1
export TASK18_XLLM_ENGRAM_HASH_STATE="$root/engram/engram_hash_state.bin"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
exec bash ./run_xllm_cann93_bench.sh "$model" "$pool" "$root/log/standby-aisbench.lock" 32768 65536 131072 262144
