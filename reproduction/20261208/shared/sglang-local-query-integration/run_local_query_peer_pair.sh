#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -e "$1")
pool=$(realpath -e "$2")
legacy=$(realpath -e "$3")
cd "$root"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit && -s peer-rebind.json ]]

finish() {
    local result=$?
    printf '%s\n' "$result" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

for role in control candidate; do
    trial="$root/$role"
    printf '%s\n' "$role" >pair.phase
    bash "$trial/run_sglang_a3_tail_formal.sh" "$trial" "$root/smoke-reference" \
        "$pool" "$legacy" "$root/readiness-recipe" "" 65536 >"$trial/peer-controller.log" 2>&1
    [[ $(cat "$trial/formal.exit") == 0 ]]
done
cmp -- control/fixed-answer-65536.json candidate/fixed-answer-65536.json
