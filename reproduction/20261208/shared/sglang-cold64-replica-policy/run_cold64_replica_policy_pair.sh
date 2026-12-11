#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
prior=$(realpath -e "$2")
capture=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
cd "$job"
exec {lease}>pair.lock
flock -n "$lease"
[[ ! -e pair.exit && $(cat "$prior/pair.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

pid=$(cat "$capture/audit.pid")
deadline=$((SECONDS+5400))
until [[ -s "$capture/audit.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$capture/audit.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 15
done
[[ $(cat "$capture/audit.exit") == 0 ]]
printf '%s\n' calibrating-from-live-cold64 >pair.phase
python3 -B fit_same_dp_replica_policy.py "$capture" >policy.json
python3 -B - <<'PY'
import json
from pathlib import Path

if not json.loads(Path('policy.json').read_bytes())['rules']:
    raise SystemExit(78)
PY
candidate=$(mktemp -d "$job/candidate.XXXXXX")
control=$(mktemp -d "$job/control.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
printf '%s\n' "$control" >control.path
python3 -B stage_cold64_replica_policy.py "$prior/control" "$candidate" policy.json >candidate-binding.json
python3 -B - "$prior/control" "$control" <<'PY' >control-binding.json
import json
from pathlib import Path
import sys
from stage_graph_query_readback import stage
from stage_cold64_replica_policy import PINS

print(json.dumps(stage(*(Path(s) for s in sys.argv[1:]), *PINS, build_backend=None, run_label='replica-control'), indent=2))
PY
for role in candidate control; do
    arm=$(cat "$role.path")
    printf '%s\n' "running-$role" >pair.phase
    bash "$arm/run_sglang_a3_tail_formal.sh" "$arm" "$prior/smoke-reference" \
        "$pool" "$legacy" "$prior/readiness-recipe" "" 65536 >"$role.log" 2>&1
    [[ $(cat "$arm/formal.exit") == 0 ]]
    cmp -- "$prior/control/fixed-answer-65536.json" "$arm/fixed-answer-65536.json"
done
printf '%s\n' paired-and-fixed-answers-passed >pair.phase
