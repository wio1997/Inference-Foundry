#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Verified image staging directory is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
benchmark_lock=$(realpath -- "${3:?Shared benchmark lock is required}")
scope=()
if [[ -n "${4:-}" ]]; then
  [[ "$4" =~ ^[0-7]$ ]]
  legacy=$(realpath -- "${5:?Shared legacy device lock directory is required with a physical card}")
  [[ -d "$legacy" ]]
  scope=("$4" "$legacy")
fi
[[ -s "$stage/image-verified.json" && -f "$stage/stage_xllm_a3_current_image.sh" ]]
cd -- "$stage"
exec {queue_fd}>image-importer.lock
flock -n "$queue_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >image-importer.exit.next
  mv -f -- image-importer.exit.next image-importer.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 43200))
while ((SECONDS < deadline)); do
  status=0
  bash stage_xllm_a3_current_image.sh "$stage" import "$pool" "$benchmark_lock" "${scope[@]}" || status=$?
  if ((status != 73)); then
    exit "$status"
  fi
  sleep 60
done
exit 73
