#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
model=$(realpath -- "${1:?Pinned W8A8 checkpoint directory is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
benchmark_lock=$(realpath -- "${3:?Shared benchmark lock is required}")
phase=log/xllm-a3-current-formal
exec {queue_fd}>"$phase.lock"
flock -n "$queue_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >"$phase.exit.next"
  mv -f -- "$phase.exit.next" "$phase.exit"
}
trap finish EXIT
trap 'exit 143' TERM

image_stage=$(cat log/active-xllm-a3-current-image.txt)
[[ "$image_stage" == "$root/xllm-a3-current-image."* ]]
deadline=$((SECONDS + 43200))
for file in log/xllm-a3-current-package-received.exit "$image_stage/image-importer.exit"; do
  until [[ -s "$file" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
  done
  status=$(cat "$file")
  [[ "$status" == 0 ]] || exit "$status"
done

source "$root/acquire_910c_node.sh"
while ((SECONDS < deadline)); do
  if timeout --kill-after=3 15 npu-smi info >"$phase.npu.txt.next" 2>/dev/null; then
    mv -f -- "$phase.npu.txt.next" "$phase.npu.txt"
    if task18_910c_node_idle "$phase.npu.txt" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
      status=0
      XLLM_RUNTIME_PROFILE=current TASK18_XLLM_DEVICE_WAIT_SECONDS=180 \
        timeout --kill-after=45 19000 bash run_xllm_cann93_bench.sh "$model" "$pool" "$benchmark_lock" || status=$?
      run=$(cat log/active-xllm-a3-current-run.txt)
      [[ "$status" == 73 && "$run" == "$root/xllm-a3-current-run."* && ! -e "$run/container.id" ]] ||
        exit "$status"
    fi
  fi
  sleep 60
done
exit 75
