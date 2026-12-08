#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
previous_xllm=$(realpath -- "$2")
shift 2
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

sha256sum --check --strict --quiet inputs.sha256
pid=$(cat "$previous_xllm/tier.pid")
deadline=$((SECONDS + 7200))
printf 'waiting-xllm-tuning\n' >queue.phase
until [[ -s "$previous_xllm/tier.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
printf 'starting-bounded-replay-prefill-interval-0\n' >queue.phase
bash run_sglang_a3_tail_formal.sh "$stage" "$@" 262144 >formal-controller.log 2>&1
