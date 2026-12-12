#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
selected=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
tools=$(realpath -e "$6")
instrumentation=()
if [[ -n ${7:-} ]]; then
    [[ $7 == --subcalls ]]
    instrumentation=(--subcalls)
fi
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
arm=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$arm" >candidate.path
printf 'staging\n' >run.phase
python3 -B stage_c256_scheduler_interval_trial.py "$reference" "$selected" "$arm" "${instrumentation[@]}" >source-binding.json
printf 'running-diagnostic\n' >run.phase
bash "$arm/run_sglang_a3_tail_formal.sh" "$arm" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 262144 >diagnostic.log 2>&1
[[ $(cat "$arm/formal.exit") == 0 ]]
cmp -- "$selected/fixed-answer-262144.json" "$arm/fixed-answer-262144.json"
python3 -B audit_c256_scheduler_intervals.py "$arm" "$tools" >interval-audit.json.next
mv -f -- interval-audit.json.next interval-audit.json
printf 'audited\n' >run.phase
