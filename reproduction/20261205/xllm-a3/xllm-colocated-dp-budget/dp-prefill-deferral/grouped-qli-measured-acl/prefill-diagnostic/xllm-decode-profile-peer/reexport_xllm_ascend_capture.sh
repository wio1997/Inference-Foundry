#!/usr/bin/env bash
set -euo pipefail
umask 077

run=$(realpath -- "$1")
stage=$(realpath -- "$2")
cd "$stage"
exec {lock}>reexport.lock
flock -n "$lock"
finish() { local status=$?; printf '%s\n' "$status" >reexport.exit.next; mv -- reexport.exit.next reexport.exit; }
trap finish EXIT
trap 'exit 143' TERM

python3 - "$run/decode-profile-capture.json" <<'PY'
import json
import sys
from pathlib import Path

receipt = json.loads(Path(sys.argv[1]).read_bytes())
assert receipt["capture_succeeded"]
assert receipt["start_http_status"] == receipt["stop_http_status"] == 200
assert len(receipt["rank_argv_sha256"]) == len(receipt["streams"]) == 16
PY

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
for rank in 0 8; do
    capture=$(python3 - "$run/rank-$rank.log" <<'PY'
from pathlib import Path
import re
import sys

paths = set(re.findall(r"NPU profiling data flushed to: (\S+)\. Export with:",
                        Path(sys.argv[1]).read_text(errors="replace")))
path, = paths
print(path)
PY
    )
    capture=$(realpath -- "$capture")
    [[ "$capture" == "$run/profile/xllm_npu_"* ]]
    copy="$stage/rank-$rank-raw"
    mkdir "$copy"
    # Failed parsing can leave incomplete SQLite outputs that suppress reparsing.
    tar --exclude='*/sqlite' --exclude='*/mindstudio_profiler_output' -C "$capture" -cf - . |
        tar -xf - -C "$copy"
    mapfile -t inputs < <(find "$copy" -mindepth 1 -maxdepth 1 -type d -name 'PROF_*' -print)
    (( ${#inputs[@]} == 1 ))
    timeout --kill-after=20 1800 docker run --rm --runtime runc --network none --cpus 4 --memory 24g \
        --label task=TASK-18 --label "task18.run=xllm-profile-reexport-$rank" \
        --security-opt seccomp=unconfined --ulimit core=0:0 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -v "$copy:/capture" --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.3.0/set_env.sh
            msprof --export=on --type=text --output="/capture/$1"
        ' msprof-export "${inputs[0]##*/}" >"rank-$rank-export.log" 2>&1
    mapfile -t tables < <(find "$copy" -type f \( -name 'op_summary_*.csv' -o -name 'kernel_details*.csv' \) -print | sort)
    (( ${#tables[@]} > 0 ))
    printf '%s\n' "${tables[@]}" >"rank-$rank-tables.txt"
    sha256sum "${tables[@]}" >"rank-$rank-tables.sha256"
done
