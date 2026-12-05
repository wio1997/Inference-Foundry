#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
model=$(realpath -- "${1:?Pinned W8A8 checkpoint directory is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
benchmark_lock=$(realpath -- "${3:?Shared AISBench lock is required}")
exec {queue_fd}>log/formal-kv97-retry.lock
flock -n "$queue_fd"

deadline=$((SECONDS + 34200))
for prior in deepinfer-pr285-single-wv-layout-retry sglang-two-donor-formal-wv-layout-retry; do
  until [[ -s "log/$prior.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 20
  done
done

save_status() {
  local stage=$1 status=$2
  printf '%s\n' "$status" >"log/$stage.exit.next"
  mv -f -- "log/$stage.exit.next" "log/$stage.exit"
}

deepinfer_status=$(cat log/deepinfer-pr285-single-wv-layout-retry.exit)
if ((deepinfer_status != 0)); then
  deepinfer_status=0
  DEEPINFER_910C_CPU_WV_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.97 \
    timeout --kill-after=45 16500 bash run_deepinfer_pr285_single.sh "$model" "$pool" || deepinfer_status=$?
fi
save_status deepinfer-pr285-single-kv97 "$deepinfer_status"

sglang_status=$(cat log/sglang-two-donor-formal-wv-layout-retry.exit)
if ((sglang_status == 75)); then
  runtime=$(cat sglang-fusion-inputs/active-formal-candidate-runtime.txt)
  numeric="$(cat log/active-sglang-two-donor-smoke.txt)/portable-numeric-summary.json"
  sglang_status=0
  timeout --kill-after=45 16500 bash run_sglang_two_donor_smoke.sh \
    "$runtime" "$pool" "$benchmark_lock" "$numeric" || sglang_status=$?
fi
save_status sglang-two-donor-formal-kv97 "$sglang_status"
((deepinfer_status == 0 && sglang_status == 0))
