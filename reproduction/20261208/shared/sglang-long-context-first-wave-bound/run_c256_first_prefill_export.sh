#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
cd "$job"
exec {guard}>device-analysis.lock
flock -n "$guard"
[[ ! -e device-analysis.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >device-analysis.exit.next
    mv -f -- device-analysis.exit.next device-analysis.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-diagnostic\n' >device-analysis.phase
if [[ ${2:-} == --stopped-capture ]]; then
    [[ -s device-client-window.early.json ]]
else
    pid=$(cat controller.pid)
    deadline=$((SECONDS+5400))
    until [[ -s run.exit ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s run.exit ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 20
    done
fi
stage=$(realpath -e -- "$(cat candidate.path)")
[[ "$stage" == "$job/candidate."* ]]
python3 -B - "$stage/runtime/c256-first-prefill" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
directories = (root / "pure", root / "mixed") if (root / "pure").is_dir() else (root,)
for directory in directories:
    status = json.loads((directory / "TP4-receipt.json").read_bytes())
    assert status["marker_closed"] and status["profiler_stopped"]
PY
(cd profile-tools && sha256sum --check --strict --quiet SHA256SUMS)
printf 'exporting\n' >device-analysis.phase
name="task18-c256-first-prefill-export-${job##*.}"
timeout --kill-after=20 1500 docker run --rm --pull=never --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory=12g \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_VISIBLE_DEVICES=void \
    -v "$job:$job" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -w "$job" \
    --entrypoint /bin/bash sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
    "$job/profile-tools/export_c256_first_prefill_in_container.sh" "$job" "$stage"
printf 'linked\n' >device-analysis.phase
