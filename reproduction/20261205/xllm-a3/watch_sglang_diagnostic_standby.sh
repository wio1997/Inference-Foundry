#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
[[ -s log/standby-ready.json ]]

finish() {
  local status=$?
  printf '%s\n' "$status" >log/standby-watch.exit.next
  mv -f log/standby-watch.exit.next log/standby-watch.exit
}
trap finish EXIT
trap 'exit 143' TERM

source "$root/acquire_910c_node.sh"
declare -F task18_910c_node_idle >/dev/null || {
  printf '%s\n' 'The standby watcher requires the current 910C readiness helper' >&2
  exit 66
}
snapshot=log/standby-watch.npu.txt
deadline=$((SECONDS + 7200))
while ((SECONDS < deadline)); do
  if timeout --kill-after=3 15 npu-smi info >"$snapshot.next" 2>/dev/null; then
    mv -f "$snapshot.next" "$snapshot"
    if task18_910c_node_idle "$snapshot" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
      cp -- "$snapshot" log/standby-candidate-idle.npu.txt.next
      mv -f log/standby-candidate-idle.npu.txt.next log/standby-candidate-idle.npu.txt
      date -Is >log/standby-candidate-idle.time.next
      mv -f log/standby-candidate-idle.time.next log/standby-candidate-idle.time
      exit 0
    fi
  fi
  sleep 30
done
exit 75
