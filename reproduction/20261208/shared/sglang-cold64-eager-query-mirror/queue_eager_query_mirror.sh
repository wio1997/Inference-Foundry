#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
previous=$(realpath -e "$2")
shift 2
[[ $# == 7 || $# == 8 ]] || exit 64
variant=${8:-eager-query-mirror}
case "$variant" in
    eager-query-mirror|reference-repeat) ;;
    *) exit 64 ;;
esac
cd "$job"
exec {guard}>queue.lock
flock -n "$guard"
[[ ! -e queue.exit && ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
printf 'waiting-for-preceding-trial\n' >queue.phase
deadline=$((SECONDS + 3600))
until [[ -s "$previous/trial.exit" ]]; do
    previous_pid=$(cat "$previous/trial.pid")
    ps -p "$previous_pid" -o args= | grep -Fq "$previous/" || [[ -s "$previous/trial.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$previous/trial.exit") == 0 ]]
printf 'starting-%s-trial\n' "$variant" >queue.phase
bash "$job/run_graph_query_readback.sh" "$job" "${@:1:7}" "$variant" &
child=$!
printf '%s\n' "$child" >trial.pid
trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
wait "$child"
printf '%s-trial-verified\n' "$variant" >queue.phase
