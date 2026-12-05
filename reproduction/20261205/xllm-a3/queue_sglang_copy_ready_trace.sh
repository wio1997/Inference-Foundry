#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
pool=$(realpath -- "${1:?910C device lock directory is required}")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "${2:?Legacy device lock directory is required}")
runtime=$(cat log/trace-runtime.txt)
tools=$(cat log/copy-ready-tools-current.txt)
variant=${3:-copy-ready}
prior=
case "$variant" in
  copy-ready) phase=log/single-trace-copy-ready ;;
  dp-coordination)
    phase=log/single-trace-dp-coordination
    prior=log/prefill-device-windows.exit
    export TASK18_SGLANG_DP_SPEC_PREFILL_COORDINATION=1
    ;;
  dp-control)
    phase=log/single-trace-dp-control
    prior=log/single-trace-dp-coordination.exit
    export TASK18_SGLANG_DP_SPEC_PREFILL_COORDINATION=0
    ;;
  dp-coordination-retry)
    phase=log/single-trace-dp-coordination-retry
    prior=log/single-trace-dp-control.exit
    export TASK18_SGLANG_DP_SPEC_PREFILL_COORDINATION=1
    export TASK18_SGLANG_DP_ENGRAM_OVERLAY
    TASK18_SGLANG_DP_ENGRAM_OVERLAY=$(cat log/dp-verify-padding-engram.path)
    if [[ -s log/dp-verify-padding-sparse.path ]]; then
      export TASK18_SGLANG_DP_SPARSE_OVERLAY
      TASK18_SGLANG_DP_SPARSE_OVERLAY=$(cat log/dp-verify-padding-sparse.path)
    fi
    ;;
  *) exit 64 ;;
esac
[[ "$runtime" == "$root/sglang-diagnostic-inputs/two-donor-runtime."* ]]
[[ "$tools" == "$root/sglang-diagnostic-inputs/following-batch-tools."* ]]
[[ $(sha256sum "$tools/sglang_scheduler_trace.py" | cut -d ' ' -f 1) == a58e774144e837fcf93a10b12b6578c10c41696c23cf0964b937e2487e7b0d18 ]]
exec {guard_fd}>"$phase.lock"
flock -n "$guard_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >"$phase.exit.next"
  mv -f -- "$phase.exit.next" "$phase.exit"
}
trap finish EXIT
trap 'exit 143' TERM
source "$root/acquire_910c_node.sh"
declare -F task18_910c_node_idle >/dev/null || exit 66

deadline=$((SECONDS + 43200))
while [[ -n "$prior" && ! -s "$prior" ]]; do
  (( SECONDS < deadline )) || exit 75
  sleep 30
done
if [[ "$variant" == dp-coordination || "$variant" == dp-coordination-retry ]]; then
  status=$(cat "$prior")
  [[ "$status" == 0 ]] || exit "$status"
fi
snapshot="$phase.npu.txt"
while (( SECONDS < deadline )); do
  if timeout --kill-after=3 15 npu-smi info >"$snapshot.next" 2>/dev/null; then
    mv -f -- "$snapshot.next" "$snapshot"
    if task18_910c_node_idle "$snapshot" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
      status=0
      TASK18_SGLANG_TRACE_DEVICE_WAIT_SECONDS=180 timeout --kill-after=45 7800 \
        bash run_sglang_mixed_trace.sh "$runtime" "$pool" "$tools" 262144 isolated || status=$?
      run=$(cat log/active-sglang-mixed-trace.txt)
      [[ "$status" == 73 && "$run" == "$runtime/mixed-trace."* && ! -e "$run/server.log" ]] || exit "$status"
    fi
  fi
  sleep 30
done
exit 75
