#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
prerequisite_exit=${1:?Prior prerequisite result path is required}
pool=$(realpath -- "${2:?Shared device lock directory is required}")
runtime=$(cat log/trace-runtime.txt)
tools=$(cat log/prefill-device-tools.txt)
prior=${3:-log/single-trace-following-mode-after-build.exit}
exec {queue_fd}>log/prefill-device-windows.lock
flock -n "$queue_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >log/prefill-device-windows.exit.next
  mv -f -- log/prefill-device-windows.exit.next log/prefill-device-windows.exit
}
trap finish EXIT
trap 'exit 143' TERM

source "$root/acquire_910c_node.sh"
declare -F task18_910c_node_idle >/dev/null || {
  printf '%s\n' 'The diagnostic queue requires the current 910C readiness helper' >&2
  exit 66
}
deadline=$((SECONDS + 35000))
until [[ -s "$prior" && -s "$prerequisite_exit" ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 45
done

snapshot=log/prefill-device-windows.npu.txt
run_trace_when_idle() {
  local trace_tools=$1 step=$2 status
  while ((SECONDS < deadline)); do
    if timeout --kill-after=3 15 npu-smi info >"$snapshot.next" 2>/dev/null; then
      mv -f -- "$snapshot.next" "$snapshot"
      if task18_910c_node_idle "$snapshot" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
        status=0
        TASK18_SGLANG_PREFILL_PROFILE_STEP="$step" TASK18_SGLANG_TRACE_DEVICE_WAIT_SECONDS=180 \
          timeout --kill-after=45 7800 bash run_sglang_mixed_trace.sh \
          "$runtime" "$pool" "$trace_tools" 262144 isolated || status=$?
        run=$(cat log/active-sglang-mixed-trace.txt)
        [[ "$status" == 73 && "$run" == "$runtime/mixed-trace."* && ! -e "$run/server.log" ]] ||
          return "$status"
      fi
    fi
    sleep 60
  done
  return 75
}

prior_status=$(cat "$prior")
case "$prior_status" in
  0) ;;
  73)
    [[ $# == 2 ]] || exit "$prior_status"
    run=$(cat log/active-sglang-mixed-trace.txt)
    [[ "$run" == "$runtime/mixed-trace."* && ! -e "$run/server.log" ]]
    following_tools=$(cat log/following-mode-tools.txt)
    run_trace_when_idle "$following_tools" ""
    printf '%s\n' "$run" >log/single-trace-following-mode-recovery.txt
    ;;
  *) exit "$prior_status" ;;
esac

for step in 1 32; do
  run_trace_when_idle "$tools" "$step"
  run=$(cat log/active-sglang-mixed-trace.txt)
  [[ "$run" == "$runtime/mixed-trace."* && $(cat "$run/requested-prefill-profile-step.txt") == "$step" ]]
  grep -q 'profile_member.py/marker-recorded' "$run"/events/scheduler-*.jsonl
  raw=$(find "$run/events" -maxdepth 3 -type d -name '*_ascend_pt' -print -quit)
  [[ -n "$raw" ]]
  printf '%s\n' "$run" >"log/prefill-device-step-$step.txt"
done
