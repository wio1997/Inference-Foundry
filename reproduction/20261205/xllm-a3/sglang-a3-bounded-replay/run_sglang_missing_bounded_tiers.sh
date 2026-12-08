#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
current=$(realpath -- "$2")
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
pid=$(cat "$current/queue.pid")
deadline=$((SECONDS + 10800))
printf 'waiting-same-host-fusion-cold256\n' >queue.phase
until [[ -s "$current/queue.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
cp -- "$current/queue.exit" cold256-observed.exit
if [[ $(cat cold256-observed.exit) != 0 ]]; then
    printf 'classify-predecessor-container-exit-before-device-reuse\n' >queue.phase
    exit 76
fi
seed=
if [[ -s "$current/formal.exit" && -s "$current/launch-review.json" ]]; then
    seed="$current"
fi
printf 'starting-bounded-sglang-32k-64k-128k\n' >queue.phase
bash run_sglang_a3_tail_formal.sh "$stage" "$stage/smoke-reference" "$pool" "$legacy" "$recipe" "$seed" \
    32768 65536 131072 >formal-controller.log 2>&1
