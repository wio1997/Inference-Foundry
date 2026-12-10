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
printf 'running-cold64-prefill-qkv-overlap\n' >trial.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 65536 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-65536.json" "$stage/fixed-answer-65536.json"
accepted=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$stage/runtime" --profiles 65536 >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B - "$stage" "$accepted" >formal-overlap-hits.json.next <<'PY'
from collections import Counter
from hashlib import sha256
import json,re,sys
from pathlib import Path
stage,accept=map(Path,sys.argv[1:])
source=accept.read_bytes()
clock=next(row["SQLite_timestamp_contract"] for row in json.loads(source)["phase_checks"]
           if row["phase"]=="formal" and row["input_tokens"]==65536)
first,last=clock["SQLite_first_request_wall"],clock["SQLite_last_request_wall"]
log=(stage/"runtime/baseline/sglang/server.log").read_bytes()
pat=re.compile(rb"TASK18_C64_PREFILL_QKV_OVERLAP rank=(\d+) layer=(\d+) rows=(8192) step=(\d+) wall_ns=(\d+)")
matches=[tuple(map(int,m.groups())) for m in pat.finditer(log)]
formal=Counter(rank for rank,_,_,_,wall in matches if first<=wall/1e9<=last)
if set(formal)!=set(range(16)):
    raise ValueError(f"Missing actual formal overlap markers on ranks: {sorted(set(range(16))-formal.keys())}")
print(json.dumps({"scope":"One sampled marker per 16 eligible Prefill forwards per rank.",
                  "formal_marker_counts_by_rank":dict(sorted(formal.items())),
                  "accepted_phases_sha256":sha256(source).hexdigest(),"server_log_sha256":sha256(log).hexdigest(),
                  "fixed_answer_sha256":sha256((stage/"fixed-answer-65536.json").read_bytes()).hexdigest()},
                 indent=2))
PY
mv -f -- formal-overlap-hits.json.next formal-overlap-hits.json
printf 'cold64-prefill-qkv-overlap-verified\n' >trial.phase
