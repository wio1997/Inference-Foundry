#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
short=$(realpath -- "$2")
control=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
recipe=$(realpath -- "$6")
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
sha256sum --check --strict --quiet replica-inputs.sha256
[[ $(cat "$control/formal.exit") == 0 && -s "$control/fixed-answer-262144.json" ]]
pid=$(cat "$short/queue.pid")
deadline=$((SECONDS + 12000))
printf 'waiting-same-host-bounded-short-tiers\n' >queue.phase
until [[ -s "$short/queue.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
cp -- "$short/queue.exit" short-observed.exit
if [[ $(cat short-observed.exit) != 0 ]]; then
    printf 'classify-predecessor-container-exit-before-device-reuse\n' >queue.phase
    exit 76
fi
printf 'starting-bounded-sglang-256k-interval-2\n' >queue.phase
bash run_sglang_a3_tail_formal.sh "$stage" "$stage/smoke-reference" "$pool" "$legacy" "$recipe" "$control" \
    262144 >formal-controller.log 2>&1
