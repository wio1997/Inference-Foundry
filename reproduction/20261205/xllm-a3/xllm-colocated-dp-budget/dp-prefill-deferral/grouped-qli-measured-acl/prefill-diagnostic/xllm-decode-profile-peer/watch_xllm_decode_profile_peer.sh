#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -- "$1")
stage=$(realpath -- "$2")
cd "$stage"
exec {guard}>export.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >export.exit.next; mv -- export.exit.next export.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet analysis-inputs.sha256
deadline=$((SECONDS + 14500))
until [[ -s "$root/peer-profile.exit" ]]; do
    (( SECONDS < deadline )) || exit 73
    sleep 45
done
test "$(cat "$root/peer-profile.exit")" = 0
diagnostic=$(cat "$root/diagnostic.path")
run=$(realpath -- "$(cat "$diagnostic/active-diagnostic.path")")
[[ "$run" == "$root/xllm-v41-acl-trial."* ]]
python3 - "$run/decode-profile-capture.json" <<'PY'
import json,sys
from pathlib import Path
data=json.loads(Path(sys.argv[1]).read_bytes())
assert data["capture_succeeded"]
assert data["start_http_status"] == data["stop_http_status"] == 200
assert len(data["rank_argv_sha256"]) == 16
PY
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
for rank in 0 8; do
    capture=$(python3 - "$run/rank-$rank.log" <<'PY'
from pathlib import Path
import re,sys
matches=re.findall(r"NPU profiling data flushed to: (\S+)\. Export with:", Path(sys.argv[1]).read_text(errors="replace"))
directory,=set(matches)
print(directory)
PY
    )
    capture=$(realpath -- "$capture")
    [[ "$capture" == "$run/profile/xllm_npu_"* ]]
    timeout --kill-after=20 1800 docker run --rm --runtime runc --network none --cpus 3 --memory 12g \
        --label task=TASK-18 --label "task18.run=xllm-decode-profile-export-$rank" \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -v "$capture:/capture" --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.3.0/set_env.sh
            msprof --export=on --output=/capture
        ' >"rank-$rank-export.log" 2>&1
    mapfile -t tables < <(find "$capture" -type f -name 'kernel_details*.csv' -print | sort)
    (( ${#tables[@]} > 0 ))
    python3 -B summarize_xllm_ascend_capture.py "${tables[@]}" >"rank-$rank-summary.json.next"
    mv -- "rank-$rank-summary.json.next" "rank-$rank-summary.json"
done
