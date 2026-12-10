#!/usr/bin/env bash
set -euo pipefail
job=$1
trace=$2
cann=/usr/local/Ascend/cann-9.2.0
set +u
source "$cann/set_env.sh"
set -u
tools="$job/profile-tools"
mkdir -p -- "$job/device-analysis"
shopt -s nullglob
valid=0
for status in "$trace"/following-device-*.json; do
    stem=${status%.json}
    out="$job/device-analysis/${stem##*/}"
    mkdir -p -- "$out"
    if ! match=$(python3 -B - "$trace" "$status" <<'PY'
import json,sys
from pathlib import Path
trace,status=map(Path,sys.argv[1:])
capture=json.loads(status.read_bytes())
assert capture["profiler_stopped"] and capture["marker_closed"]
assert capture["global_extend"] is True
assert capture["mode"] in ("prefill","idle")
assert (capture["dp_rank"],capture["rank"]) in ((0,0),(1,4),(2,8),(3,12))
assert capture["local_tokens"]==(8192 if capture["mode"]=="prefill" else 0)
scheduler=[]
for file in trace.glob("scheduler-*.jsonl"):
    terminal=json.loads(file.read_bytes().splitlines()[-1])
    if all(terminal.get(key)==capture[key] for key in ("rank","dp_rank","clock")) \
            and terminal.get("request_id")==capture["related_previous_request"]:
        scheduler.append(file)
file,=scheduler
print(capture["rank"],file)
PY
    ); then continue; fi
    read -r device scheduler <<<"$match"
    mapfile -t raw < <(find "$stem" -maxdepth 2 -type d -name '*_ascend_pt' | sort)
    (("${#raw[@]}" == 1)) || continue
    # The fixed CANN 9.2 image's executable exporter lacks the correlated device table
    # on the verified prior capture, so start with the same offline Python TEXT path.
    if ! nice -n 15 python3 -B "$tools/analyse_ascend_profile.py" "${raw[0]}" \
        --work "$out/python" --cann-root "$cann" >"$out/export.log" 2>&1; then continue; fi
    mapfile -t views < <(find "$out/python" -type f -name trace_view.json | sort)
    (("${#views[@]}" == 1)) || continue
    view=${views[0]}
    if nice -n 15 python3 -B "$tools/audit_following_prefill_device.py" "$status" "$scheduler" \
        "$view" "${view%/*}/kernel_details.csv" --device-id "$device" >"$out/mapped.json.next" 2>"$out/map.log"; then
        mv -f -- "$out/mapped.json.next" "$out/mapped.json"
        ((valid+=1))
    fi
done
((valid>0))
