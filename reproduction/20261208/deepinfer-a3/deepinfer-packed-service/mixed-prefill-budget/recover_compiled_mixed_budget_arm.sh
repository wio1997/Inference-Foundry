#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
original=$(realpath -- "$2")
stage=$(realpath -- "$3")
after=$(realpath -- "$4")
bundle=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
tools=$(realpath -- "$9")
cd "$stage"
finish() { local rc=$?; printf '%s\n' "$rc" >recovery.exit.next; mv -f recovery.exit.next recovery.exit; }
trap finish EXIT
trap 'exit 143' TERM
exec {guard}>recovery.lock
flock -n "$guard"

wait_for() {
    local dir=$1 marker=$2 handle=$3 end=$((SECONDS + 18000)) pid
    pid=$(cat "$dir/$handle")
    while [[ ! -s "$dir/$marker" ]]; do
        if (( SECONDS >= end )) || [[ ! -d "/proc/$pid" ]]; then return 73; fi
        sleep 45
    done
}

wait_for "$original" queue.exit queue.pid
if [[ $(cat "$original/queue.exit") == 0 ]]; then
    printf '%s\n' 'Original pair qualified; no recovery launched.'
    exit 0
fi
test "$(cat "$original/arm-0.exit")" = 0
grep -Fq 'Phases with compilation excluded from steady-state scoring' "$original/arm-4096.log"
seed=$(realpath -- "$(cat "$original/arm-4096.path")")
[[ "$seed" == "$root/deepinfer-pr285/single-run."* && -d "$seed/triton" ]]
python3 - "$seed" "$bundle/extension.sha256" <<'PY'
import json, sys
from pathlib import Path

run, digest = map(Path, sys.argv[1:])
expected = digest.read_text().strip()
assert json.loads((run / 'mixed-budget-runtime.json').read_bytes()) == {
    'sha256': expected, 'mixed_prefill_max_tokens': 4096, 'prefill_any_attempt_interval': 1}
for phase, count in (('warmup', 16), ('formal', 32)):
    payload = json.loads((run / 'aisbench' / f'{phase}_65536_validated.json').read_bytes())
    r = payload['request']
    assert (r['input_tokens'], r['output_tokens'], r['successful'], r['max_concurrency']) == (65536, 1024, count, 16)
    assert r['exact_actual_inputs_match_shared_dataset'] and payload['timing']['SQLite_contained_by_CLI_wall']
    if not payload['steady_activity_passed'] and (payload['changed_compile_artifacts'] or payload['compile_markers']):
        break
else:
    raise ValueError('No compile-affected, valid-input phase to seed')
PY

# Respect the already queued follow-ups. The original runner acquires the shared device leases.
wait_for "$after" queue.exit queue.pid
bash ./run_packed_mixed_budget_pair.sh "$root" "$bundle" "$seed" "$model" "$pool" "$legacy" 4096

combined="$stage/recovered-pair"
mkdir "$combined"
cp "$original/arm-0.path" "$original/arm-0.exit" "$combined/"
cp arm-4096.path arm-4096.exit "$combined/"
printf '0\n' >"$combined/pair.exit"
expected=$(cat "$bundle/extension.sha256")
PYTHONPATH="$tools${PYTHONPATH:+:$PYTHONPATH}" python3 -B "$tools/audit_mixed_prefill_budget_pair.py" \
    "$combined" "$tools" "$expected" >recovered-audit.json.next
mv -f recovered-audit.json.next recovered-audit.json
