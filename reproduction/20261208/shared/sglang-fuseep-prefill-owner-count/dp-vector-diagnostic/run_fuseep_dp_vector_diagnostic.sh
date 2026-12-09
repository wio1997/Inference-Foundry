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

# The prior container completed scoring and answers; only the mixed-DP
# observation gate failed. It must have relinquished its device scope.
[[ $(cat "$preceding/candidate.exit") == 1 && -s "$preceding/unhit-cold32-pair.json" ]]
old=$(cat "$preceding/candidate.path")
[[ $(cat "$old/formal.exit") == 0 ]]
[[ -z $(docker ps --filter "label=task18.run=$(cat "$old/name")" --format '{{.Names}}') ]]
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
task18_910c_node_idle spare-npu-before.txt 4096 || exit 73
mkdir -p launcher-pool launcher-legacy
printf '%s\n' running-eager-dp-vector-diagnostic >diagnostic.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$control/smoke-reference" \
   "$job/launcher-pool" "$job/launcher-legacy" "$control/peer-support/recipe" "" 32768 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
python3 -B stage_fuseep_dp_vector_diagnostic.py collect "$stage" dp-vector-diagnostic.json.next
mv -f -- dp-vector-diagnostic.json.next dp-vector-diagnostic.json
printf '%s\n' dp-vector-diagnostic-complete >diagnostic.phase
