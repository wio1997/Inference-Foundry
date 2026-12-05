#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
model=$(realpath -- "${1:?Pinned W8A8 checkpoint directory is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
benchmark_lock=$(realpath -- "${3:?Shared AISBench lock is required}")
stage=xllm-cann93-device-resume
exec {queue_fd}>"log/$stage.queue.lock"
flock -n "$queue_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >log/xllm-cann93-bench-resume.exit.next
  mv -f -- log/xllm-cann93-bench-resume.exit.next log/xllm-cann93-bench-resume.exit
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

[[ $(cat log/xllm-cann93-device-build.exit) == 1 ]]
[[ ! -s "log/$stage.exit" ]]
deadline=$((SECONDS + 55000))
for phase in xllm-cann93-opapi-repair-v2 deepinfer-pr285-single-kv97 sglang-two-donor-formal-kv97; do
  until [[ -s "log/$phase.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
  done
  if [[ "$phase" == xllm-cann93-opapi-repair-v2 ]]; then
    [[ $(cat "log/$phase.exit") == 0 ]]
  fi
done

build_status=0
(
  exec {build_fd}>log/xllm-cann93-native-build.lock
  flock -n "$build_fd"
  timeout --kill-after=45 16500 bash run_xllm_cann93_build.sh "$pool"
) >"log/$stage.log" 2>&1 || build_status=$?
printf '%s\n' "$build_status" >"log/$stage.exit.next"
mv -f -- "log/$stage.exit.next" "log/$stage.exit"
((build_status == 0)) || exit "$build_status"

TASK18_XLLM_BUILD_PHASE="$stage" timeout --kill-after=45 15500 \
  bash run_xllm_cann93_bench.sh "$model" "$pool" "$benchmark_lock"
