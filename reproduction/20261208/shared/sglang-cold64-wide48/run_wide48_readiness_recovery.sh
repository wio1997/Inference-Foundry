#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -e "$1")
pool=$(realpath -e "$2")
legacy=$(realpath -e "$3")
cd "$root"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit && -s fresh-wide48-pair.json ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM
narrow=$(python3 -B -c 'import json;print(json.load(open("fresh-wide48-pair.json"))["narrow_stage"])')
[[ $(cat "$narrow/formal.exit") == 0 ]]
relative=$(python3 -B -c 'import json;print(json.load(open("fresh-wide48-pair.json"))["wide_stage"])')
stage=$(realpath -e "$relative")
[[ "$stage" == "$root/"* ]]
parent=$(dirname "$stage")
printf 'wide\n' >pair.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$parent/smoke-reference" "$pool" "$legacy" \
    "$parent/readiness-recipe" "" 65536 >"$stage/pair-controller.log" 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
