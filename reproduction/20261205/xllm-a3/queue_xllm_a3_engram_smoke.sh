#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
model=$(realpath -- "${1:?Verified checkpoint directory is required}")
pool=$(realpath -- "${2:?Existing node pool locks are required}")
legacy=$(realpath -- "${3:?Existing legacy pool locks are required}")
hash_state=$(realpath -- "${4:?Verified checkpoint Engram sidecar is required}")
[[ "$hash_state" == "$root/"* && -s "$hash_state" && -s "${hash_state%.bin}.json" ]]
[[ -s log/relay-verified.txt && -s image/image-ready.txt && -s log/model-audit.json ]]
[[ -f log/local-smoke-bench.lock && -d "$pool" && -d "$legacy" ]]
phase=log/xllm-a3-engram-smoke-retry
exec {guard_fd}>"$phase.lock"
flock -n "$guard_fd"
finish() {
  local status=$?
  printf '%s\n' "$status" >"$phase.exit.next"
  mv -- "$phase.exit.next" "$phase.exit"
}
trap finish EXIT
trap 'exit 143' TERM
source "$root/acquire_910c_node.sh"

deadline=$((SECONDS + 21600))
while (( SECONDS < deadline )); do
  if timeout --kill-after=3 15 npu-smi info >"$phase.npu.txt.next" 2>/dev/null; then
    mv -f -- "$phase.npu.txt.next" "$phase.npu.txt"
    if task18_910c_node_idle "$phase.npu.txt" 16384; then
      status=0
      XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root" TASK18_XLLM_SMOKE_NO_DRAFT=1 \
        TASK18_XLLM_ENGRAM_HASH_STATE="$hash_state" TASK18_XLLM_DEVICE_WAIT_SECONDS=30 \
        TASK18_LEGACY_NPU_LOCK_DIR="$legacy" timeout --kill-after=45 3150 \
        bash "$root/run_xllm_cann93_bench.sh" "$model" "$pool" log/local-smoke-bench.lock || status=$?
      [[ "$status" == 73 ]] || exit "$status"
    fi
  fi
  sleep 60
done
exit 73
