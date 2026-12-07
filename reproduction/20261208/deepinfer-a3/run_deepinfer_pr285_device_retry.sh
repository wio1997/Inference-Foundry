#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
model=$(realpath -- "${1:?Pinned W8A8 checkpoint directory is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
benchmark_lock=${3:?Shared benchmark lock is required}

deadline=$((SECONDS + 20000))
until [[ -s log/vllm-reference-observer-retry.exit ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 30
done

binding_status=0
timeout --kill-after=25 2950 bash validate_deepinfer_pr285_provider.sh "$pool" || binding_status=$?
printf '%s\n' "$binding_status" >log/deepinfer-pr285-provider-device-check.exit

deepinfer_status=75
if ((binding_status == 0)); then
  deepinfer_status=0
  timeout --kill-after=45 16500 bash run_deepinfer_pr285_single.sh "$model" "$pool" || deepinfer_status=$?
fi
printf '%s\n' "$deepinfer_status" >log/deepinfer-pr285-single-retry.exit

fusion_status=75
if ((deepinfer_status == 0)); then
  runtime=$(cat sglang-fusion-inputs/active-formal-candidate-runtime.txt)
  numeric="$(cat log/active-sglang-two-donor-smoke.txt)/portable-numeric-summary.json"
  fusion_status=0
  timeout --kill-after=45 16500 bash run_sglang_two_donor_smoke.sh "$runtime" "$pool" "$benchmark_lock" "$numeric" || fusion_status=$?
fi
printf '%s\n' "$fusion_status" >log/sglang-two-donor-formal-retry.exit
((binding_status == 0 && deepinfer_status == 0 && fusion_status == 0))
