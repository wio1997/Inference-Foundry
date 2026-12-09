#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
pair=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
coord=$(realpath -e -- "$4")
cd "$job"
exec {guard}>diagnostic.lock
flock -n "$guard"
finish() { local rc=$?; printf '%s\n' "$rc" >diagnostic.exit.next; mv -f -- diagnostic.exit.next diagnostic.exit; }
trap finish EXIT
trap 'exit 143' TERM

printf '%s\n' waiting-for-four-prefill-split-release >diagnostic.phase
while [[ ! -s "$preceding/queue.exit" ]]; do
    kill -0 "$(cat "$preceding/queue.pid")" 2>/dev/null || [[ -s "$preceding/queue.exit" ]] || exit 76
    sleep 20
done
previous_rc=$(cat "$preceding/probe.exit")
[[ "$previous_rc" == 0 || "$previous_rc" == 137 ]]
[[ -z $(docker ps --filter "label=task18.run=$(cat "$preceding/container.name")" --format '{{.Names}}') ]]
python3 -B - "$preceding/results" <<'PYVERIFY'
import json,sys
from pathlib import Path
rows=[json.loads(p.read_bytes()) for p in sorted(Path(sys.argv[1]).glob("rank-??.json"))]
assert [r["rank"] for r in rows]==list(range(16))
assert all(len(r["cases"])==2 and all(c["same_counts"] and c["bitwise_outputs"] for c in r["cases"]) for r in rows)
PYVERIFY
control=$(realpath -e -- "$(cat "$pair/control.path")")
stage=$(realpath -e -- "$(cat candidate.path)")
[[ "$stage" == "$job/"* && "$control" == "$pair/"* ]]

exec {node_guard}>>"$coord/baai910c-103-npu.lock"
flock -n "$node_guard" || exit 73
for physical in {0..7}; do
    exec {card_guard}>>"$coord/baai910c-103-card${physical}.lock"
    flock -n "$card_guard" || exit 73
done
python3 -B - "$coord/baai910c-103-occupancy.json" <<'PY'
from pathlib import Path
import json,sys
if json.loads(Path(sys.argv[1]).read_bytes())["claims"]:
    raise SystemExit("Another run owns the node")
PY
source "$stage/acquire_910c_node.sh"
npu-smi info >spare-npu-before.txt
deadline=$((SECONDS+90))
until task18_910c_node_idle spare-npu-before.txt 4096; do
    [[ $(grep -c "No running processes found" spare-npu-before.txt || true) == 8 ]] || exit 73
    ((SECONDS < deadline)) || exit 73
    sleep 5
    npu-smi info >spare-npu-before.txt
done
mkdir -p launcher-pool launcher-legacy
printf '%s\n' running-ep16-rank-arrival-diagnostic >diagnostic.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$control/smoke-reference" \
   "$job/launcher-pool" "$job/launcher-legacy" "$control/peer-support/recipe" "" 32768 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
python3 -B stage_fuseep_owner_arrivals.py collect "$stage/runtime/fuseep-owner-arrival" owner-rank-arrivals.json.next
mv -f -- owner-rank-arrivals.json.next owner-rank-arrivals.json
printf '%s\n' ep16-rank-arrival-diagnostic-complete >diagnostic.phase
