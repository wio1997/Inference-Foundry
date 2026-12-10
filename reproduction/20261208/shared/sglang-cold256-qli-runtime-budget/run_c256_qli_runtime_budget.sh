#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'staging-cold256-qli-runtime-budget\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_c256_qli_runtime_budget.py "$control" "$candidate" >launch-contrast.json.next
mv -f -- launch-contrast.json.next launch-contrast.json
printf 'running-cold256-qli-runtime-budget\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$control/peer-support/recipe" "" 262144 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-262144.json" "$candidate/fixed-answer-262144.json"
python3 -B audit_c256_qli_runtime_budget.py "$candidate" >runtime-budget.json.next
mv -f -- runtime-budget.json.next runtime-budget.json
printf 'cold256-qli-runtime-budget-verified\n' >trial.phase
