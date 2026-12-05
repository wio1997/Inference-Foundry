#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
runtime=${1:?Pinned formal runtime is required}
pool=${2:?Shared device lock directory is required}
benchmark_lock=${3:?Shared AISBench lock is required}
numeric=${4:?Verified numerical summary is required}
exec {fd}>log/sglang-formal-on-resource-recovery.lock
flock -n "$fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >log/sglang-formal-on-resource-recovery.exit.next
  mv -f -- log/sglang-formal-on-resource-recovery.exit.next log/sglang-formal-on-resource-recovery.exit
}
trap finish EXIT
trap 'exit 143' TERM

prior=log/sglang-two-donor-formal-resource-retry.exit
deadline=$((SECONDS + 43200))
until [[ -s "$prior" ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 45
done
status=$(cat "$prior")
[[ "$status" == 73 ]] || exit "$status"
[[ ! -e "$runtime/baseline/sglang/server.log" ]]

source "$root/acquire_910c_node.sh"
snapshot=log/sglang-formal-on-resource-recovery.npu.txt
while ((SECONDS < deadline)); do
  # The observer never takes a device lock. The actual benchmark rechecks
  # this snapshot under its complete-node lease before starting the service.
  if timeout --kill-after=3 15 npu-smi info >"$snapshot.next" 2>/dev/null; then
    mv -f -- "$snapshot.next" "$snapshot"
    if task18_910c_node_idle "$snapshot" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
      status=0
      TASK18_SGLANG_DEVICE_WAIT_SECONDS=180 timeout --kill-after=45 17500 \
        bash run_sglang_two_donor_smoke.sh "$runtime" "$pool" "$benchmark_lock" "$numeric" || status=$?
      [[ "$status" == 73 && ! -e "$runtime/baseline/sglang/server.log" ]] || exit "$status"
    fi
  fi
  sleep 60
done
exit 75
