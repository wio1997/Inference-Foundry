#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
stage=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM
printf 'running-cold32-tail-small-context\n' >trial.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 32768 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-32768.json" "$stage/fixed-answer-32768.json"
accepted=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$stage/runtime" --profiles 32768 >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B - "$stage" "$accepted" >formal-tail-small-context.json.next <<'PY'
from collections import Counter
from hashlib import sha256
import json,re,sys
from pathlib import Path

stage,accepted=map(Path,sys.argv[1:])
raw=accepted.read_bytes()
clock=next(row["SQLite_timestamp_contract"] for row in json.loads(raw)["phase_checks"]
           if row["phase"]=="formal" and row["input_tokens"]==32768)
first,last=clock["SQLite_first_request_wall"],clock["SQLite_last_request_wall"]
log=(stage/"runtime/baseline/sglang/server.log").read_bytes()
allocated=[tuple(map(int,m)) for m in re.findall(
    rb"TASK18_SWATAIL_CONTEXT_READY rank=(\d+) max_rows=(\d+) ccl_buffer_size=(\d+) layers=(\d+)",log)]
assert {rank for rank,_,_,_ in allocated}==set(range(16))
assert all(cap==32 and nbytes>0 for _,cap,nbytes,_ in allocated)
assert b"TASK18_SGLANG_MEGA_MOE_READY " not in log
marker=re.compile(rb"TASK18_SWATAIL_NATIVE_MOE rank=(\d+) layer=(\d+) local_rows=(\d+) dispatch_rows=(\d+) step=(\d+) wall_ns=(\d+)")
rows=[tuple(map(int,m.groups())) for m in marker.finditer(log)]
formal=[(rank,layer,local,dispatch,step) for rank,layer,local,dispatch,step,wall in rows if first<=wall/1e9<=last]
assert all(layer==20 and 0<=local<=dispatch<=32 for _,layer,local,dispatch,_ in formal)
count=Counter(rank for rank,_,_,_,_ in formal)
assert set(count)==set(range(16))
print(json.dumps({"scope":"Device startup created only the separate tail context; every rank logged elected tail routing during the formal window.",
    "formal_marker_counts_by_rank":dict(sorted(count.items())),
    "fixed_answer_sha256":sha256((stage/"fixed-answer-32768.json").read_bytes()).hexdigest(),
    "accepted_phases_sha256":sha256(raw).hexdigest(),
    "native_cc_buffer_sizes_bytes_by_rank":dict(sorted({r:n for r,_,n,_ in allocated}.items())),
    "observed_selected_local_rows":sorted({r for _,_,r,_,_ in formal}),
    "observed_common_dispatch_rows":sorted({r for _,_,_,r,_ in formal})},indent=2))
PY
mv -f -- formal-tail-small-context.json.next formal-tail-small-context.json
printf 'cold32-tail-small-context-verified\n' >trial.phase
