#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
cd -- "$job"
exec {lock}>device-analysis.lock
flock -n "$lock"
[[ ! -e device-analysis.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >device-analysis.exit.next
    mv -f -- device-analysis.exit.next device-analysis.exit
}
trap finish EXIT

pid=$(cat run.pid)
deadline=$((SECONDS + 5400))
until [[ -s run.exit ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s run.exit ]] || exit 76
    ((SECONDS<deadline)) || exit 75
    sleep 20
done
[[ $(cat run.exit) == 0 ]] || exit 77
stage=$(realpath -e -- "$(cat candidate.path)")
[[ "$stage" == "$job/candidate."* ]]
trace="$stage/runtime/request-trace"
(cd -- "$job" && sha256sum --check --strict --quiet request-trace.sha256)
scheduler=$(python3 -B - "$trace" <<'PY'
from pathlib import Path
import json, sys
matches = []
for item in Path(sys.argv[1]).glob("scheduler-*.jsonl"):
    lines = item.read_bytes().splitlines()
    terminal = json.loads(lines[-1])
    if terminal["phase"] == "capture.status" and terminal.get("rank") == 4:
        matches.append(item)
result, = matches
print(result)
PY
)
cann=/usr/local/Ascend/cann-9.2.0
name="task18-sglang-prof-export-${job##*.}"
timeout --kill-after=20 1500 docker run --rm --runtime runc --network none --name "$name"     --label task=TASK-18 --label "task18.run=$name"     --cpus=2 --memory=12g -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1     -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_VISIBLE_DEVICES=void     -v "$job:$job" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -w "$job"     --entrypoint /bin/bash sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517     "$job/profile-tools/export_following_raw_in_container.sh" "$job" "$trace" "$scheduler" "$cann"
