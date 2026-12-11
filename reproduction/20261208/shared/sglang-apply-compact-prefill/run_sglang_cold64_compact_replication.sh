#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -e "$1")
archive=$(realpath -e "$2")
tools=$(realpath -e "$3")
datasets=$(realpath -e "$4")
model=$(realpath -e "$5")
pool=$(realpath -e "$6")
legacy=$(realpath -e "$7")
cd "$root"
exec {lease}>pair.lock
flock -n "$lease"
[[ ! -e pair.exit && ! -e control && ! -e candidate ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'restoring-pinned-comparison\n' >pair.phase
[[ $(sha256sum "$archive" | cut -d ' ' -f 1) == 258f42735d25e34373ba7109fb7801f8ccb9a9a9551e77a66f04470227f67c81 ]]
python3 -B - "$archive" <<'PY'
from pathlib import Path
import sys
import tarfile

root = Path.cwd()
with tarfile.open(sys.argv[1], "r:gz") as archive:
    members = archive.getmembers()
    assert all((root / m.name).resolve().is_relative_to(root) and (m.isdir() or m.isfile()) for m in members)
    archive.extractall(root, members)
PY
python3 -B "$tools/assemble_local_query_peer_delta.py" restore "$root" "$datasets" >peer-restore.json
python3 -B "$tools/rebind_local_query_peer_pair.py" "$root" "$model" >peer-rebind.json
python3 -B "$tools/prepare_samehost_compact_replication.py" "$root" >compact-proof.json
python3 -B - <<'PY'
import json
from pathlib import Path
import shlex

recipes = [shlex.split(Path(role, "launch.sh").read_text()) for role in ("control", "candidate")]
flags = ("SGLANG_TASK18_LOCAL_PREFILL_QUERY=1", "SGLANG_TASK18_COMPACT_WO_A=1")
assert recipes[0][-1] == recipes[1][-1]
assert all(flag not in recipes[0] and recipes[1].count(flag) == 1 for flag in flags)
for role in ("control", "candidate"):
    control = Path("control", "runtime/datasets")
    trial = Path(role, "runtime/datasets")
    assert sorted(p.name for p in control.iterdir()) == sorted(p.name for p in trial.iterdir())
Path("pair-comparison-contract.json").write_text(json.dumps({
    "engine_arguments_equal": True, "input_tokens": 65536, "candidate_flags": flags,
    "run_order": ["control", "candidate"],
}, indent=2) + "\n")
PY

for role in control candidate; do
    printf '%s\n' "$role" >pair.phase
    stage="$root/$role"
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$root/smoke-reference" \
        "$pool" "$legacy" "$root/readiness-recipe" "" 65536 >"$stage/pair-controller.log" 2>&1 &
    formal_pid=$!
    printf '%s\n' "$formal_pid" >"$stage/pair-controller.pid"
    nice -n 15 python3 -B "$tools/observe_local_query_startup.py" "$stage" "$formal_pid" \
        "$stage/startup-ownership.jsonl" >"$stage/startup-observer.log" 2>&1 &
    wait "$formal_pid"
    [[ $(cat "$stage/formal.exit") == 0 ]]
done
cmp -- control/fixed-answer-65536.json candidate/fixed-answer-65536.json
printf 'ready-for-pair-audit\n' >pair.phase
