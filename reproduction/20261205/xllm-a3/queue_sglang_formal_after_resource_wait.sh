#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
runtime=${1:?Pinned formal runtime is required}
pool=${2:?Shared device lock directory is required}
benchmark_lock=${3:?Shared AISBench lock is required}
numeric=${4:?Verified numerical summary is required}
exec {queue_fd}>log/sglang-formal-resource-retry.lock
flock -n "$queue_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >log/sglang-two-donor-formal-resource-retry.exit.next
  mv -f -- log/sglang-two-donor-formal-resource-retry.exit.next log/sglang-two-donor-formal-resource-retry.exit
}
trap finish EXIT
trap 'exit 143' TERM

prior=log/sglang-two-donor-formal-kv97.exit
deadline=$((SECONDS + 16800))
until [[ -s "$prior" ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 20
done
status=$(cat "$prior")
[[ "$status" == 73 ]] || exit "$status"
[[ ! -e "$runtime/baseline/sglang/server.log" ]]

TASK18_SGLANG_DEVICE_WAIT_SECONDS=5400 timeout --kill-after=45 20000 \
  bash run_sglang_two_donor_smoke.sh "$runtime" "$pool" "$benchmark_lock" "$numeric"
