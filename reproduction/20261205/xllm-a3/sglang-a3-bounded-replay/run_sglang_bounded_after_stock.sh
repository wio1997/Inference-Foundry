#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
stock=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
recipe=$(realpath -- "$5")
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
pid=$(cat "$stock/stock.pid")
deadline=$((SECONDS + 10800))
printf 'waiting-same-host-sglang-stock\n' >queue.phase
until [[ -s "$stock/stock.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
cp -- "$stock/stock.exit" stock-observed.exit
printf 'starting-four-tier-bounded-sglang\n' >queue.phase
bash run_sglang_a3_tail_formal.sh "$stage" "$stage/smoke-reference" "$pool" "$legacy" "$recipe" "" \
    32768 65536 131072 262144 >formal-controller.log 2>&1
