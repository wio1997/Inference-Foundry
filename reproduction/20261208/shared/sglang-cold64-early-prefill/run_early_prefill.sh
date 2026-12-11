#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
cd "$job"
exec {guard}>diagnostic.lock
flock -n "$guard"
[[ ! -e diagnostic.exit && $(cat "$reference/pair.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >diagnostic.exit.next
    mv -- diagnostic.exit.next diagnostic.exit
}
trap finish EXIT
trap 'exit 143' TERM

candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
printf '%s\n' staging >diagnostic.phase
python3 -B stage_early_prefill.py "$reference/control" "$candidate" >source-binding.json
python3 -B arm_early_prefill.py "$candidate/runtime" "$job/diagnostic.exit" >arm.log 2>&1 &
arm_pid=$!
printf '%s\n' "$arm_pid" >arm.pid
printf '%s\n' running-early-prefill >diagnostic.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/readiness-recipe" "" 65536 >service-and-bench.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
wait "$arm_pid"
cmp -- "$reference/control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
test -s "$candidate/runtime/early-prefill/prof-active-tp0/capture.json"
printf '%s\n' captured-and-fixed-answers-passed >diagnostic.phase
