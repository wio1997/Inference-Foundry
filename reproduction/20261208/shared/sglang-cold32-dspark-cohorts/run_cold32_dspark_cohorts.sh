#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
metrics_tools=$(realpath -e "$6")
cd "$job"
exec {guard}>trace.lock
flock -n "$guard"
[[ ! -e trace.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trace.exit.next
    mv -- trace.exit.next trace.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
printf 'staging\n' >trace.phase
python3 -B stage_cold32_cohorts.py "$control" "$candidate" >source-binding.json
printf 'serving\n' >trace.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 32768 >service-and-trace.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-32768.json" "$candidate/fixed-answer-32768.json"
python3 -B audit_cold32_dspark_cohorts.py "$candidate" "$metrics_tools" >trace-audit.json.next
mv -- trace-audit.json.next trace-audit.json
printf 'audited\n' >trace.phase
