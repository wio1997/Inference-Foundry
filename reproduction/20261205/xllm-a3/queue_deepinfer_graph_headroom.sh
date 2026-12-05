#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
model=$(realpath -- "${1:?Pinned W8A8 checkpoint directory is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
previous=$(realpath -- "${3:?Prior 97% launch directory is required}")
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
exec {queue_fd}>log/deepinfer-graph-headroom.lock
flock -n "$queue_fd"

finish() {
  local rc=$?
  printf '%s\n' "$rc" >log/deepinfer-graph-headroom.exit.next
  mv -f -- log/deepinfer-graph-headroom.exit.next log/deepinfer-graph-headroom.exit
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

[[ $(cat log/deepinfer-pr285-single-kv97.exit) == 78 ]]
[[ $(cat "$previous/gpu-memory-utilization.txt") == 0.97 ]]
grep -Fq 'GPU blocks: 11028' "$previous/engine.log"
grep -Fq 'Tried to allocate 210.00 MiB' "$previous/engine.log"
grep -Fq 'self.model_runner.capture_model(self.gpu_cache)' "$previous/engine.log"

prior=log/sglang-two-donor-formal-kv97.exit
if [[ -s log/sglang-two-donor-formal-resource-retry.pid ]]; then
  prior=log/sglang-two-donor-formal-resource-retry.exit
fi
deadline=$((SECONDS + 38000))
until [[ -s "$prior" ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 30
done

source "$root/acquire_910c_node.sh"
snapshot=log/deepinfer-graph-headroom.npu.txt
while ((SECONDS < deadline)); do
  if timeout --kill-after=3 15 npu-smi info >"$snapshot.next" 2>/dev/null; then
    mv -f -- "$snapshot.next" "$snapshot"
    if task18_910c_node_idle "$snapshot" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
      status=0
      DEEPINFER_910C_CPU_WV_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964 \
        TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=180 timeout --kill-after=45 16500 \
        bash run_deepinfer_pr285_single.sh "$model" "$pool" || status=$?
      active=$(cat log/active-deepinfer-pr285-single.txt)
      [[ "$status" == 73 && "$active" == "$root/deepinfer-pr285/single-run."* &&
         ! -e "$active/engine.log" ]] || exit "$status"
    fi
  fi
  sleep 60
done
exit 75
