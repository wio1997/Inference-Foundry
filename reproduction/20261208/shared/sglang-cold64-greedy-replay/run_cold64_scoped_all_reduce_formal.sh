#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
diagnostic=$(realpath -e "$2")
deterministic=$(realpath -e "$3")
control=$(realpath -e "$4")
pool=$(realpath -e "$5")
legacy=$(realpath -e "$6")
recipe=$(realpath -e "$7")
cd "$job"
exec {guard}>queue.lock
flock -n "$guard"
[[ ! -e queue.exit && ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

printf 'waiting-for-scoped-all-reduce-diagnostic\n' >queue.phase
pid=$(cat "$diagnostic/trial.pid")
deadline=$((SECONDS + 3600))
until [[ -s "$diagnostic/trial.exit" ]]; do
    ps -p "$pid" -o args= | grep -Fq "$diagnostic/" || [[ -s "$diagnostic/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
[[ $(cat "$diagnostic/trial.exit") == 0 ]]
python3 -B - "$diagnostic/layer-replay.json" "$deterministic/layer-replay.json" <<'PY'
import json
from pathlib import Path
import sys

local, global_ = (json.loads(Path(p).read_bytes()) for p in sys.argv[1:])
chunks = [chunk for pairs in local["comparisons"].values() for pair in pairs for chunk in pair["chunks"]]
assert len(chunks) == 96
assert all(chunk["matched_chunks"] == 1 and not chunk["different_snapshot_shapes"]
           and chunk["different_tensors"] == 0 for chunk in chunks)
assert local["tp_reduced_output_agreement"] == {"groups": 48, "different_across_ranks": 0}
predictions = [[r["first_token_top_logprobs"][0] for r in arm["target_only_requests"]]
               for arm in (local, global_)]
assert len(predictions[0]) == len(predictions[1]) == 3
assert all(row == predictions[0][0] for row in predictions[0])
assert {r["id"] for arm in predictions for r in arm} == {predictions[0][0]["id"]}
PY

printf 'running-scoped-all-reduce-formal\n' >queue.phase
TASK18_FORMAL_ATTENTION_REDUCTION=scoped-all-reduce bash "$job/run_graph_query_readback.sh" \
    "$job" "$control" "$pool" "$legacy" "$recipe" \
    4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714 \
    b966a92732d57f407cc6f7df27181e2fb0eb7f6e026c30743bad11fefd8487ae \
    a269fbec592f645ea90eb25b63061c68f66d1f8f548568617221bfb48d0d15b9 \
    reference-repeat >formal-controller.log 2>&1 &
child=$!
printf '%s\n' "$child" >trial.pid
trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
wait "$child"
trap 'exit 143' TERM

python3 -B - "$job" <<'PY' >scoped-all-reduce-formal-hits.json.next
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

job = Path(sys.argv[1])
stage = Path((job / "candidate.path").read_text().strip())
accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
raw = accepted.read_bytes()
clock, = (p["SQLite_timestamp_contract"] for p in json.loads(raw)["phase_checks"]
          if p["phase"] == "formal" and p["input_tokens"] == 65536)
first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
created = re.findall(rb"TASK18_HC_AICPU_ROW_GROUP rank=(\d+) start=(\d+) buffer_mib=64", log)
assert sorted((int(rank), int(start)) for rank, start in created) == [(rank, rank // 4 * 4) for rank in range(16)]
hits = defaultdict(list)
pattern = rb"TASK18_ATTN_SCOPED_AICPU_ALL_REDUCE rank=(\d+) layer=(\d+) calls=(\d+) rows=(\d+) wall_ns=(\d+)"
for match in re.finditer(pattern, log):
    rank, layer, calls, rows, timestamp = map(int, match.groups())
    if first <= timestamp / 1e9 <= last:
        hits[rank].append({"layer": layer, "calls": calls, "rows": rows})
assert set(hits) == set(range(16)), sorted(hits)
print(json.dumps({"accepted_sha256": sha256(raw).hexdigest(), "formal_hits_by_rank": hits}, indent=2))
PY
mv -- scoped-all-reduce-formal-hits.json.next scoped-all-reduce-formal-hits.json
printf 'scoped-all-reduce-formal-verified\n' >queue.phase
