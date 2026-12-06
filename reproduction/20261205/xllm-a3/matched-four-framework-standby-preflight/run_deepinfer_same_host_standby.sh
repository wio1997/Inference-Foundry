#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
test "$(cat preflight.exit)" = 0
model=$(cat model.path)
pool=$(cat pool.path)
legacy=$(cat legacy.path)
launcher=$(cat standby-launcher.path)
[[ "$launcher" == "$root"/log/deepinfer-packed-service.*/run_deepinfer_pr285_single.sh ]]
unset TASK18_DEEPINFER_RETRY_PROFILES TASK18_DEEPINFER_PACKED_PREFILL_DIR TASK18_DEEPINFER_PREFILL_OVERLAY
unset TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS TASK18_DEEPINFER_SEED_RUN
export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964 TASK18_DEEPINFER_PHASE_SECONDS=5400
exec bash "$launcher" "$model" "$pool" formal
