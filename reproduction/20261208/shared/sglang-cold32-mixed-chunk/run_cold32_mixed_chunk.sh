#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
legacy=$(realpath -e -- "$4")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'staging-cold32-mixed-chunk\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B prepare_cold32_mixed_chunk.py "$reference" "$candidate" >mixed-launch-review.json
printf 'running-cold32-mixed-chunk\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 32768 >formal.log 2>&1
[[ "$(cat "$candidate/formal.exit")" == 0 ]]
cmp -- "$reference/fixed-answer-32768.json" "$candidate/fixed-answer-32768.json"
printf 'cold32-mixed-chunk-collected\n' >trial.phase
