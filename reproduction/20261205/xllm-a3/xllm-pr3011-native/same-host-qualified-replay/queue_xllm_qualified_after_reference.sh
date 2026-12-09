#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e -- "$1")
datasets=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
cd -- "$work"
exec {guard}>qualified-replay-queue.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >qualified-replay-queue.exit.next
    mv -f -- qualified-replay-queue.exit.next qualified-replay-queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

url=$(cat qualified-relay-url)
sha=$(cat qualified-relay-sha)
pid=$(cat vllm-reference-cache-retry.pid)
deadline=$((SECONDS+5400))
printf 'waiting-for-active-vllm-reference\n' >qualified-replay-queue.phase
until [[ -s vllm-reference.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s vllm-reference.exit ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat vllm-reference.exit) == 0 ]] || exit 77

printf 'running-xllm-qualified-replay\n' >qualified-replay-queue.phase
bash ./import_xllm_qualified_replay.sh "$work" "$datasets" "$model" "$pool" "$url" "$sha"
printf 'xllm-qualified-replay-complete\n' >qualified-replay-queue.phase
