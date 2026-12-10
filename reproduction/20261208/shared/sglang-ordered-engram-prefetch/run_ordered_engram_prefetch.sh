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

printf 'staging-cold32-ordered-engram-prefetch\n' >trial.phase
python3 -B check_ordered_engram_prefetch.py \
    "$reference/runtime/continuation_G95_replica_model_fix_20261115/candidate/deepseek_v4.py" >cpu-contract.log
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B prepare_ordered_engram_prefetch.py "$reference" "$candidate" >ordered-launch-review.json
printf 'running-cold32-ordered-engram-prefetch\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 32768 >formal-controller.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-32768.json" "$candidate/fixed-answer-32768.json"
printf 'auditing-cold32-ordered-engram-prefetch\n' >trial.phase
python3 -B audit_ordered_engram_prefetch.py "$reference" "$job" >ordered-engram-prefetch-pair.json.next
mv -f -- ordered-engram-prefetch-pair.json.next ordered-engram-prefetch-pair.json
printf 'complete\n' >trial.phase
