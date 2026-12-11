#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
probe=$(realpath -e "$2")
probe_pid=$3
prior_pair=$(realpath -e "$4")
archive=$(realpath -e "$5")
tools=$(realpath -e "$6")
data=$(realpath -e "$7")
model=$(realpath -e "$8")
pool=$(realpath -e "$9")
legacy=$(realpath -e "${10}")
cd "$job"
exec {lease}>runner.lock
flock -n "$lease"
[[ ! -s run.exit ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'awaiting-rendered-device-proof\n' >run.phase
until [[ -s "$probe/pipeline.exit" ]]; do
    kill -0 "$probe_pid" 2>/dev/null || [[ -s "$probe/pipeline.exit" ]] || exit 76
    sleep 15
done
[[ $(cat "$probe/pipeline.exit") == 0 && $(cat "$prior_pair/pair.exit") == 0 ]]
python3 -B "$tools/qualify_rendered_compact_return.py" "$probe" >probe-proof.json.next
mv -- probe-proof.json.next probe-proof.json

printf 'restoring-cold64-compact-arm\n' >run.phase
[[ $(sha256sum "$archive" | cut -d' ' -f1) == 258f42735d25e34373ba7109fb7801f8ccb9a9a9551e77a66f04470227f67c81 ]]
pair=$(mktemp -d "$job/pair.XXXXXX")
printf '%s\n' "$pair" >pair.path
python3 -B - "$archive" "$pair" <<'PY'
from pathlib import Path
import sys
import tarfile

root = Path(sys.argv[2]).resolve()
with tarfile.open(sys.argv[1], "r:gz") as source:
    members = source.getmembers()
    assert all((root / m.name).resolve().is_relative_to(root) and (m.isdir() or m.isfile()) for m in members)
    source.extractall(root, members)
PY
python3 -B "$tools/assemble_local_query_peer_delta.py" restore "$pair" "$data" >"$pair/peer-restore.json"
python3 -B "$tools/rebind_local_query_peer_pair.py" "$pair" "$model" >"$pair/peer-rebind.json"
python3 -B "$tools/stage_compact_formal_arm.py" "$pair" >"$pair/compact-arm-proof.json"
python3 -B "$tools/fix_local_query_shadow_gate.py" "$pair/candidate" compact "$pair/compact-arm-proof.json" >"$pair/shadow-gate-proof.json"
printf 'running-cold64-compact-arm\n' >run.phase
bash "$pair/candidate/run_sglang_a3_tail_formal.sh" "$pair/candidate" "$pair/smoke-reference" \
    "$pool" "$legacy" "$pair/readiness-recipe" "" 65536 >formal-controller.log 2>&1
[[ $(cat "$pair/candidate/formal.exit") == 0 ]]
printf 'formal-and-fixed-answers-passed\n' >run.phase
