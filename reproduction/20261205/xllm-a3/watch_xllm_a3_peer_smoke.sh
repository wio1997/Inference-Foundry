#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
host=${1:?Trusted peer address is required}
peer_stage=${2:?Verified peer build directory is required}
pool=${3:?Peer device pool lock directory is required}
legacy=${4:?Peer legacy device lock directory is required}
[[ "$host" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
[[ "$peer_stage" =~ ^/[[:alnum:]_./-]+/task-18-xllm-current-build\.[[:alnum:]]+$ ]]
[[ "$pool" == /* && "$legacy" == /* ]]
phase=log/xllm-a3-current-peer-smoke-watch
exec {queue_fd}>"$phase.lock"
flock -n "$queue_fd"
finish() {
  local status=$?
  printf '%s\n' "$status" >"$phase.exit.next"
  mv -f -- "$phase.exit.next" "$phase.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 43200))
while (( SECONDS < deadline )); do
  if [[ -s log/active-xllm-a3-current-run.txt ]]; then
    primary=$(cat log/active-xllm-a3-current-run.txt)
    if [[ "$primary" == "$root/xllm-a3-current-run."* && -s "$primary/container.id" ]]; then
      printf '%s\n' 'Primary xLLM campaign started; peer smoke is unnecessary.'
      exit 0
    fi
  fi

  status=0
  { printf 'cd %q\npool=%q\nlegacy=%q\n' "$peer_stage" "$pool" "$legacy"; cat <<'PEER'
set -euo pipefail
umask 077
test -s log/xllm-a3-peer-smoke-model.path
source ./acquire_910c_node.sh
snap=log/xllm-a3-current-peer-smoke-watch.npu.txt
if ! timeout --kill-after=3 15 npu-smi info >"$snap.next" 2>/dev/null; then exit 73; fi
mv -f "$snap.next" "$snap"
task18_910c_node_idle "$snap" 16384 || exit 73
model=$(cat log/xllm-a3-peer-smoke-model.path)
status=0
XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$PWD" TASK18_XLLM_DEVICE_WAIT_SECONDS=30 \
  TASK18_LEGACY_NPU_LOCK_DIR="$legacy" timeout --kill-after=45 3150 \
  bash run_xllm_cann93_bench.sh "$model" "$pool" log/local-smoke-bench.lock || status=$?
if [[ "$status" == 73 && -s log/active-xllm-a3-current-peer-smoke.txt ]]; then
  run=$(cat log/active-xllm-a3-current-peer-smoke.txt)
  [[ "$run" == "$PWD/xllm-a3-current-peer-smoke."* && ! -e "$run/container.id" ]] || exit 1
fi
exit "$status"
PEER
  } | ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 "root@$host" || status=$?
  [[ "$status" == 73 ]] || exit "$status"
  sleep 60
done
exit 75
