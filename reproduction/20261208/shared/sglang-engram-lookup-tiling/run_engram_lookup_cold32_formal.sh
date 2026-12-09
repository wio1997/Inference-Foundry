#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
pair=$(realpath -e -- "$2")
probe=$(realpath -e -- "$3")
coord=$(realpath -e -- "$4")
cd "$job"
exec {guard}>engram-formal.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM
[[ $(cat "$probe/probe.exit") == 0 ]]
python3 -B - "$probe/device.jsonl" <<'PY'
import json,sys
from pathlib import Path
rows=[json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines() if s.startswith("{")]
assert len(rows)==8
assert all(row["results"][1]["tile_rows"]==4 and row["results"][1]["bitwise_equal"] for row in rows)
assert all(row["results"][1]["stream_ms"][1]<row["results"][1]["stream_ms"][0] for row in rows if row["count"]>=8192)
PY
control=$(realpath -e -- "$(cat "$pair/control.path")")
[[ "$control" == "$pair/"* && $(cat "$control/formal.exit") == 0 ]]
stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
python3 -B stage_engram_lookup_formal.py "$control" "$stage" engram_lookup_rowloop.py >engram-launch-review.json
mkdir -p "$stage/runtime/baseline/sglang"
source "$stage/acquire_910c_node.sh"
prefix=baai910c-103
exec {node_lock}>>"$coord/$prefix-npu.lock"
flock -n "$node_lock" || exit 73
for physical in {0..7}; do
    exec {card_lock}>>"$coord/$prefix-card$physical.lock"
    flock -n "$card_lock" || exit 73
done
python3 -B - "$coord/$prefix-occupancy.json" <<'PY'
from pathlib import Path
import json,sys
if json.loads(Path(sys.argv[1]).read_bytes())["claims"]:
    raise SystemExit("Another run owns the node")
PY
deadline=$((SECONDS + 90))
npu-smi info >npu-before.txt
until task18_910c_node_idle npu-before.txt 4096; do
    [[ $(grep -c 'No running processes found' npu-before.txt || true) == 8 ]] || exit 73
    ((SECONDS < deadline)) || exit 73
    sleep 5
    npu-smi info >npu-before.txt
done
mkdir -p launcher-pool launcher-legacy
printf '%s\n' running-cold32-engram-rowloop >trial.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$control/smoke-reference" \
    "$job/launcher-pool" "$job/launcher-legacy" "$control/peer-support/recipe" "" 32768 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp "$control/fixed-answer-32768.json" "$stage/fixed-answer-32768.json"
printf '%s\n' cold32-engram-rowloop-qualified >trial.phase
