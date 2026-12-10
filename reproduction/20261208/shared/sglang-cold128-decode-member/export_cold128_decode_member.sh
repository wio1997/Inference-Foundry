#!/usr/bin/env bash
set -euo pipefail
job=$1
trace=$2
cann=/usr/local/Ascend/cann-9.2.0
set +u
source "$cann/set_env.sh"
set -u
tools="$job/decode-analysis-tools"
mkdir -- "$job/decode-analysis"
out="$job/decode-analysis"
python3 -B - "$trace" "$tools" >"$out/identity.json" <<'PY'
import json
from pathlib import Path
import sys

trace = Path(sys.argv[1]).resolve(strict=True)
sys.path.insert(0, sys.argv[2])
from map_member_profile import scheduler_membership

matches = []
for path in sorted(trace.glob("scheduler-*.jsonl")):
    rows = [(i, json.loads(line)) for i, line in enumerate(path.read_text().splitlines(), 1) if line.strip()]
    if any(row.get("phase") == "profiler.member" and row.get("source") == "profile_member.py/marker-recorded"
           for _, row in rows):
        member, *_ = scheduler_membership(rows)
        assert member["mode"] == "decode" and member["batch_size"] == 4
        assert member["global_extend_for_profile"] is False
        directory = trace / f"device-mixed-decode-TP{member['rank']}-step{member['step']}"
        raw, = sorted(directory.glob("*_ascend_pt"))
        matches.append({"scheduler": str(path), "raw": str(raw), "rank": member["rank"]})
match, = matches
print(json.dumps(match))
PY
mapfile -t files < <(python3 -B -c \
    'import json,sys; x=json.load(open(sys.argv[1])); print(x["scheduler"]); print(x["raw"])' "$out/identity.json")
(( ${#files[@]} == 2 ))
nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "${files[1]}" \
    --work "$out/python" --cann-root "$cann" >"$out/export.json" 2>"$out/export.log"
mapfile -t views < <(find "$out/python" -type f -name trace_view.json)
(( ${#views[@]} == 1 ))
kernels="${views[0]%/*}/kernel_details.csv"
[[ -s "${views[0]}" && -s "$kernels" ]]
nice -n 15 python3 -B "$tools/summarize_sglang_decode_graph_replay.py" \
    "${files[0]}" "${views[0]}" "$kernels" >"$out/graph-replay.json.next"
mv -f -- "$out/graph-replay.json.next" "$out/graph-replay.json"
