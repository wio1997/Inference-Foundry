#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
sglang=$(realpath -- "$3")
shift 3
cd "$stage"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
pid=$(cat "$sglang/formal.pid")
deadline=$((SECONDS + 14400))
printf 'waiting-sglang-split5\n' >queue.phase
until [[ -s "$sglang/queue.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
printf 'starting-cold128-bounded-mega256\n' >queue.phase
bash run_pr3011_bounded_mega_tier.sh "$root" "$stage" "$@" 131072 256 >candidate.log 2>&1
