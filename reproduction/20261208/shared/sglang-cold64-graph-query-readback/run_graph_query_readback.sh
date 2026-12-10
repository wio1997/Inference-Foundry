#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
accepted_hash=$6
launch_hash=$7
inputs_hash=$8
variant=${9:-graph-query}
case "$variant" in
    graph-query) stage_script=stage_graph_query_readback.py ;;
    eager-query-mirror) stage_script=stage_eager_query_mirror.py ;;
    reference-repeat) stage_script=stage_cold64_reference_repeat.py ;;
    *) exit 64 ;;
esac
profile=65536
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
printf 'staging-cold64-%s\n' "$variant" >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B "$stage_script" "$control" "$candidate" \
    "$accepted_hash" "$launch_hash" "$inputs_hash" >launch-contrast.json
printf 'running-cold64-%s\n' "$variant" >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" "$profile" >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-$profile.json" "$candidate/fixed-answer-$profile.json"
accepted=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$candidate/runtime" --profiles "$profile" >qualified-sqlite.json.next
mv -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B - "$candidate" "$accepted" <<'PY' >formal-exchange-hits.json.next
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

candidate, accepted = map(Path, sys.argv[1:])
receipt = accepted.read_bytes()
clock, = (phase["SQLite_timestamp_contract"] for phase in json.loads(receipt)["phase_checks"]
          if phase["phase"] == "formal" and phase["input_tokens"] == 65536)
first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
exchange = defaultdict(list)
for match in re.finditer(rb"TASK18_DP_SYNC_SHM rank=(\d+) calls=(\d+) wall_ns=(\d+)", log):
    rank, count, timestamp = map(int, match.groups())
    if first <= timestamp / 1e9 <= last:
        exchange[rank].append(count)
assert set(exchange) == set(range(16)), sorted(exchange)
assert all(series == sorted(set(series)) for series in exchange.values())
graphs = defaultdict(int)
pattern = rb"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) [^\n]+\] Decode batch,[^\n]+npu graph: True"
for match in re.finditer(pattern, log):
    wall = datetime.strptime(match[1].decode(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    if first <= wall.timestamp() and wall.timestamp() + 1 <= last:
        graphs[int(match[2])] += 1
assert set(graphs) == set(range(4)), sorted(graphs)
print(json.dumps({
    "scope": "Formal shared scheduler markers and NPU graph Decode batch summaries",
    "formal_counts_by_rank": dict(sorted(exchange.items())),
    "npu_decode_graph_log_counts_by_dp_group": dict(sorted(graphs.items())),
    "accepted_phases_sha256": sha256(receipt).hexdigest(),
    "fixed_answer_sha256": sha256((candidate / "fixed-answer-65536.json").read_bytes()).hexdigest(),
}, indent=2))
PY
mv -- formal-exchange-hits.json.next formal-exchange-hits.json
printf 'cold64-%s-verified\n' "$variant" >trial.phase
