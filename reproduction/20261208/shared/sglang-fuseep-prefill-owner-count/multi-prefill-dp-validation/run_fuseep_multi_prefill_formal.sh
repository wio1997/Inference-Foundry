#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
probe=$(realpath -e -- "$2")
pair=$(realpath -e -- "$3")
coord=$(realpath -e -- "$4")
cd "$job"
exec {guard}>candidate-driver.lock
flock -n "$guard"
finish() { local rc=$?; printf '%s\n' "$rc" >candidate.exit.next; mv -f -- candidate.exit.next candidate.exit; }
trap finish EXIT
trap 'exit 143' TERM

printf '%s\n' waiting-for-device-validation >candidate.phase
deadline=$((SECONDS + 1800))
until test -s "$probe/probe.exit"; do
    kill -0 "$(cat "$probe/probe.pid")" || test -s "$probe/probe.exit" || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
probe_status=$(cat "$probe/probe.exit")
[[ "$probe_status" == 0 || "$probe_status" == 124 || "$probe_status" == 137 ]]
[[ -z $(docker ps --filter "label=task18.run=$(cat "$probe/container.name")" --format '{{.Names}}') ]]

control=$(realpath -e -- "$(cat "$pair/control.path")")
candidate=$(realpath -e -- "$(cat candidate.path)")
[[ "$control" == "$pair/"* && "$candidate" == "$job/"* ]]
python3 -B - "$probe" "$candidate" <<'PY'
import json
from pathlib import Path
import sys

probe, candidate = map(Path, sys.argv[1:])
preflight = json.loads((candidate / "batch-validation-launch.json").read_bytes())
wrapper, = [r for r in preflight["changed_mounted_sources"] if r["path"].endswith("fuseep_dsv41.py")]
rows = [json.loads(f.read_bytes()) for f in sorted((probe / "results").glob("rank-??.json"))]
assert [r["rank"] for r in rows] == list(range(16))
for row in rows:
    assert row["wrapper_sha256"] == preflight["device_verified_wrapper_sha256"]
    assert {c["recv_limit"] for c in row["cases"]} == {98304, 196608}
    assert {(c["distribution"], c["recv_limit"]) for c in row["cases"]} == {
        (distribution, capacity) for distribution in ("spread", "single_owner")
        for capacity in (98304, 196608)
    }
    assert all(c["same_counts"] and c["bitwise_outputs"] for c in row["cases"])
    assert all(c["faults_rejected"] for c in row["cases"] if c["distribution"] == "spread")
PY

exec {node_guard}>>"$coord/baai910c-103-npu.lock"
flock -n "$node_guard" || exit 73
for physical in {0..7}; do
    exec {card_guard}>>"$coord/baai910c-103-card${physical}.lock"
    flock -n "$card_guard" || exit 73
done
python3 -B - "$coord/baai910c-103-occupancy.json" <<'PY'
import json
from pathlib import Path
import sys
if json.loads(Path(sys.argv[1]).read_bytes())["claims"]:
    raise SystemExit("The existing node coordinator reports a claim")
PY
source "$candidate/acquire_910c_node.sh"
npu-smi info >spare-npu-before.txt
deadline=$((SECONDS + 90))
until task18_910c_node_idle spare-npu-before.txt 4096; do
    [[ $(grep -c 'No running processes found' spare-npu-before.txt || true) == 8 ]] || exit 73
    ((SECONDS < deadline)) || exit 73
    sleep 5
    npu-smi info >spare-npu-before.txt
done
mkdir -p launcher-pool launcher-legacy
printf '%s\n' running-cold32-multi-prefill-validation >candidate.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$job/launcher-pool" "$job/launcher-legacy" "$control/peer-support/recipe" "" 32768 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-32768.json" "$candidate/fixed-answer-32768.json"
python3 -B - "$candidate" "$control" "$pair/sqlite-tools" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
import sys
candidate, control, tools = map(Path, sys.argv[1:])
log = candidate / "runtime/baseline/sglang/server.log"
rows = [tuple(map(int,m.groups())) for m in re.finditer(
    r"FuseEP batch route guard rank=(\d+) layers=(\d+).*?local_dp=(\d+)", log.read_text(errors="replace"))]
assert {entry[0] for entry in rows if entry[1] > 0} == set(range(16)), rows
a = run_path(str(tools / "audit_cold32_split_pair.py"))["compare"]
result = a(control, candidate,
    run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"],
    run_path(str(tools / "analyze_stream_timeline.py"))["load_times"],
    run_path(str(tools / "audit_common_stream_gaps.py"))["measure"],32768)
result.update(scope="Spare 910C cold 32K, retained per-layer exact-capacity arm vs multi-Prefill DP batch route validation.",
    observed_batch_route_hits=[dict(rank=r,layers=n,local_dp=d) for r,n,d in sorted(rows)],
    normalized_launch_proof_sha256=sha256((candidate/"batch-validation-launch.json").read_bytes()).hexdigest())
target = Path("cold32-multi-prefill-pair.json")
tmp = target.with_suffix(".json.next")
tmp.write_text(json.dumps(result,indent=2)+"\n")
tmp.replace(target)
PY
printf '%s\n' cold32-multi-prefill-qualified >candidate.phase
