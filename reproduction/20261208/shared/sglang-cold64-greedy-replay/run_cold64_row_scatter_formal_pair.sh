#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
diagnostic=$(realpath -e "$2")
control=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
cd "$job"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit ]]
finish() {
    printf '%s\n' "$?" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

printf 'waiting-for-row-scatter-diagnostic\n' >pair.phase
pid=$(cat "$diagnostic/trial.pid")
deadline=$((SECONDS + 3600))
until [[ -s "$diagnostic/trial.exit" ]]; do
    ps -p "$pid" -o args= | grep -Fq "$diagnostic/" || [[ -s "$diagnostic/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
[[ $(cat "$diagnostic/trial.exit") == 0 ]]
python3 -B - "$diagnostic/layer-replay.json" <<'PY'
import json
from pathlib import Path
import sys
d = json.loads(Path(sys.argv[1]).read_bytes())
assert d["verified_row_reduce_scatter_events"] == 192
PY

args=(
    "$control" "$pool" "$legacy" "$recipe"
    4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714
    b966a92732d57f407cc6f7df27181e2fb0eb7f6e026c30743bad11fefd8487ae
    a269fbec592f645ea90eb25b63061c68f66d1f8f548568617221bfb48d0d15b9
)
dependencies=(
    dp_sync_shm.py export_sglang_receipt.py prepare_cold64_tail_tokenizer.py
    prepare_fuseep_batch_validation.py prepare_graph_query_readback.py
    stage_fuseep_batch_validation_formal.py stage_graph_query_readback.py
    stage_cold64_layer_replay.py run_graph_query_readback.sh
)
for arm in all-reduce reduce-scatter; do
    destination="$job/$arm"
    mkdir -- "$destination"
    cp -- "${dependencies[@]}" "$destination/"
    cp -- stage_cold64_row_scatter_formal.py "$destination/stage_cold64_reference_repeat.py"
    (cd "$destination" && sha256sum -- "${dependencies[@]}" stage_cold64_reference_repeat.py >SHA256SUMS)
    printf 'running-%s-formal\n' "$arm" >pair.phase
    TASK18_FORMAL_ATTENTION_REDUCTION="$arm" bash "$destination/run_graph_query_readback.sh" \
        "$destination" "${args[@]}" reference-repeat >"$destination/controller.log" 2>&1 &
    child=$!
    trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
    printf '%s\n' "$child" >"$destination/trial.pid"
    wait "$child"
    trap 'exit 143' TERM
done

python3 -B - "$job/reduce-scatter" <<'PY' >row-scatter-formal-hits.json.next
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
clock, = (phase["SQLite_timestamp_contract"] for phase in json.loads(raw)["phase_checks"]
          if phase["phase"] == "formal" and phase["input_tokens"] == 65536)
first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
pattern = rb"TASK18_ATTN_ROW_REDUCE_SCATTER rank=(\d+) layer=(\d+) calls=(\d+) rows=(\d+) wall_ns=(\d+)"
hits = defaultdict(list)
for match in re.finditer(pattern, log):
    rank, layer, calls, rows, timestamp = map(int, match.groups())
    if first <= timestamp / 1e9 <= last:
        hits[rank].append({"layer": layer, "calls": calls, "rows": rows})
assert set(hits) == set(range(16)), sorted(hits)
print(json.dumps({"accepted_sha256": sha256(raw).hexdigest(), "formal_hits_by_rank": hits}, indent=2))
PY
mv -- row-scatter-formal-hits.json.next row-scatter-formal-hits.json
printf 'cold64-formal-pair-verified\n' >pair.phase
