#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
capacity_exit=${1:?Prior DeepInfer capacity-check result path is required}
pool=$(realpath -- "${2:?Shared device lock directory is required}")
runtime=$(cat log/trace-runtime.txt)
tools=$(cat log/prefill-device-tools.txt)
prior=log/single-trace-following-mode-after-build.exit
exec {queue_fd}>log/prefill-device-windows.lock
flock -n "$queue_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >log/prefill-device-windows.exit.next
  mv -f -- log/prefill-device-windows.exit.next log/prefill-device-windows.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 35000))
until [[ -s "$prior" && -s "$capacity_exit" ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 45
done
[[ $(cat "$prior") == 0 ]]

for step in 1 32; do
  TASK18_SGLANG_PREFILL_PROFILE_STEP="$step" timeout --kill-after=45 7800 \
    bash run_sglang_mixed_trace.sh "$runtime" "$pool" "$tools" 262144 isolated
  run=$(cat log/active-sglang-mixed-trace.txt)
  [[ "$run" == "$runtime/mixed-trace."* && $(cat "$run/requested-prefill-profile-step.txt") == "$step" ]]
  grep -q 'profile_member.py/marker-recorded' "$run"/events/scheduler-*.jsonl
  raw=$(find "$run/events" -maxdepth 3 -type d -name '*_ascend_pt' -print -quit)
  [[ -n "$raw" ]]
  printf '%s\n' "$run" >"log/prefill-device-step-$step.txt"
done
