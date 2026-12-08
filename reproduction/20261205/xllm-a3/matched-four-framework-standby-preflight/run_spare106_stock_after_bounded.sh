#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
current=$(realpath -- "$2")
cd -- "$stage"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet stock-queue-inputs.sha256
pid=$(cat "$current/formal.pid")
deadline=$((SECONDS + 14400))
printf 'waiting-same-host-bounded-four-tiers\n' >queue.phase
until [[ -s "$current/formal.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
if [[ $(cat "$current/formal.exit") != 0 ]]; then
    printf 'classify-predecessor-container-exit-before-device-reuse\n' >queue.phase
    exit 76
fi
export TASK18_REFERENCE_GUARD_ROOT="$stage" TASK18_SGLANG_DEVICE_WAIT_SECONDS=2700
printf 'starting-same-host-stock-four-tiers\n' >queue.phase
bash run_sglang_same_host_standby.sh stock "$stage/stock-aisbench.lock" >stock-controller.log 2>&1
