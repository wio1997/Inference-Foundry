#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
predecessor=$(realpath -e "$2")
control=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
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

printf 'waiting-for-first-draft-pair-release\n' >queue.phase
pid=$(cat "$predecessor/pair.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$predecessor/pair.exit" ]]; do
    ps -p "$pid" -o args= | grep -Fq "$predecessor/" || [[ -s "$predecessor/pair.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
[[ $(cat "$predecessor/pair.exit") == 0 ]]

printf 'running-selected-target-verify-fp32\n' >queue.phase
TASK18_FORMAL_ATTENTION_REDUCTION=selected-target-verify-fp32 bash "$job/run_graph_query_readback.sh" \
    "$job" "$control" "$pool" "$legacy" "$recipe" \
    4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714 \
    b966a92732d57f407cc6f7df27181e2fb0eb7f6e026c30743bad11fefd8487ae \
    a269fbec592f645ea90eb25b63061c68f66d1f8f548568617221bfb48d0d15b9 \
    reference-repeat >formal-controller.log 2>&1 &
child=$!
printf '%s\n' "$child" >trial.pid
trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
wait "$child"
trap 'exit 143' TERM
[[ $(cat trial.exit) == 0 ]]
printf 'selected-target-verify-fp32-verified\n' >queue.phase
