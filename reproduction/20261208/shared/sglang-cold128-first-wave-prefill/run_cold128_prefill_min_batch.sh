#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
support=$(realpath -e -- "$6")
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

printf '%s  first-wave-cadence.json\n' 9965490ce27ea73331dcb8fb9c64dbe388ca3c471b6b35386d21cf2e1c881e4b | sha256sum --check --strict --quiet
printf 'waiting-for-cold128-refill-capacity\n' >trial.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/trial.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]]
printf 'staging-cold128-prefill-minbs\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_cold128_prefill_min_batch.py "$reference" "$candidate" >launch-contrast.json
printf 'running-cold128-prefill-minbs\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$support/smoke-reference" \
    "$pool" "$legacy" "$support/peer-support/recipe" "" 131072 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-131072.json" "$candidate/fixed-answer-131072.json"
grep -m 1 'server_args=' "$candidate/runtime/baseline/sglang/server.log" |
    grep -qE "['\"]prefill_decode_interval_min_bs['\"]: 2([,}])"
accepted=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$candidate/runtime" --profiles 131072 >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B - "$reference" "$candidate" >paired-prefill-minbs.json.next <<'PY_RESULT'
import json
from pathlib import Path
import sys

from audit_cold128_dynamic_tokenizer import examine

baseline, candidate = map(Path, sys.argv[1:])
print(json.dumps({"baseline": examine(baseline, True, 131072),
                  "prefill_min_batch": examine(candidate, True, 131072)}, indent=2))
PY_RESULT
mv -f -- paired-prefill-minbs.json.next paired-prefill-minbs.json
printf 'cold128-prefill-minbs-formal-verified\n' >trial.phase
