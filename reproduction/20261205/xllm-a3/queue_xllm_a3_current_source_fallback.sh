#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
primary=$(realpath -- "${1:?Git checkout stage is required}")
backup=$(realpath -- "${2:?Codeload archive stage is required}")
[[ "$primary" == "$root/xllm-a3-current-source."* &&
   "$backup" == "$root/xllm-a3-current-archive."* ]]
receipt=log/xllm-a3-current-source-resolution
exec {fd}>"$receipt.lock"
flock -n "$fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >"$receipt.exit.next"
  mv -f -- "$receipt.exit.next" "$receipt.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 3600))
until [[ -s "$primary/stage.exit" ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 30
done
selected=$primary
if [[ $(cat "$primary/stage.exit") != 0 ]]; then
  until [[ -s "$backup/archive.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
  done
  status=$(cat "$backup/archive.exit")
  [[ "$status" == 0 ]] || exit "$status"
  [[ -s "$backup/source.tar.gz" ]]
  ionice -c 3 nice -n 15 bash "$backup/stage_xllm_a3_current_source.sh" "$backup" "$backup"
  selected=$backup
fi
expected='2437a395e2840fe7bed127babf34f5817d3fe5d6 a48758177f34c8e115c85f0b1ce8b4ddb24729e5'
[[ $(cat "$selected/source-ready.txt") == "$expected" ]]
printf '%s\n' "$selected" >"$receipt.path.next"
mv -f -- "$receipt.path.next" "$receipt.path"
