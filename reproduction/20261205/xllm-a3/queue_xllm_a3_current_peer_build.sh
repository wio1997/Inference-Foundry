#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
pool=$(realpath -- "${1:?Peer device pool directory is required}")
legacy=$(realpath -- "${2:?Peer legacy lock directory is required}")
physical=${3:?Peer physical device is required}
[[ "$physical" =~ ^[0-7]$ ]]
[[ -s source-input/source-ready.txt && -s image/image-verified.json ]]
exec {queue_fd}>current-native-build.lock
flock -n "$queue_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >current-native-build.exit.next
  mv -f current-native-build.exit.next current-native-build.exit
}
trap finish EXIT
trap 'exit 143' TERM
touch build-peer-coordination.lock
deadline=$((SECONDS + 3600))
while ((SECONDS < deadline)); do
  status=0
  bash stage_xllm_a3_current_image.sh "$root/image" import "$pool" "$root/build-peer-coordination.lock" \
    "$physical" "$legacy" || status=$?
  case "$status" in
    0)
      printf '%s\n' 'Peer image and CPU runtime verified. Starting scoped native build.'
      TASK18_LEGACY_NPU_LOCK_DIR="$legacy" bash run_xllm_a3_current_build.sh \
        "$root/source-input" "$root/image" "$pool" physical-device "$physical"
      exit 0
      ;;
    73) sleep 30 ;;
    *) exit "$status" ;;
  esac
done
exit 75
