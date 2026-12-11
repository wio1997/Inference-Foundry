#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -e "$1")
pool=$(realpath -e "$2")
legacy=$(realpath -e "$3")
cd "$root"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit && -s cold128-pair-proof.json ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

for role in control candidate; do
    path="$root/$role"
    printf '%s\n' "$role" >pair.phase
    bash "$path/run_sglang_a3_tail_formal.sh" "$path" "$root/smoke-reference" \
        "$pool" "$legacy" "$root/readiness-recipe" "" 131072 >"$path/peer-controller.log" 2>&1
    [[ $(cat "$path/formal.exit") == 0 ]]
done
cmp -- control/fixed-answer-131072.json candidate/fixed-answer-131072.json
