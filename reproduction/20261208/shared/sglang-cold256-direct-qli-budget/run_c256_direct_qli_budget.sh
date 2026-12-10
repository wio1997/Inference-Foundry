#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
preceding=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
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

printf 'staging-cold256-direct-qli-budget\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
nice -n 15 python3 -B stage_c256_direct_qli_budget.py "$reference" "$candidate" qli_mode3_stage_events.py \
    >launch-contrast.json.next
mv -f -- launch-contrast.json.next launch-contrast.json
printf 'waiting-for-cold64-single-dp-prefill-bound\n' >trial.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/trial.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]] || exit 77

printf 'running-cold256-direct-qli-budget\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 262144 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-262144.json" "$candidate/fixed-answer-262144.json"
python3 -B audit_c256_direct_qli_budget.py "$candidate" >mode3-budget.json.next
mv -f -- mode3-budget.json.next mode3-budget.json
printf 'cold256-mode3-budget-verified\n' >trial.phase
