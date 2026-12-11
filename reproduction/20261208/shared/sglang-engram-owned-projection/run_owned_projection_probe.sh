#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -e "$1")
pool=$(realpath -e "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$3")
physical=$4
[[ "$physical" =~ ^[0-7]$ ]]
cd "$root"
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -f probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_width_probe_pair.sh
TASK18_MAX_IDLE_HBM_MIB=4096 acquire_910c_node "$pool" "$root/npu-before.txt" 60 two-physical-devices "$physical"
devices=()
visible=()
for ((id = 2 * physical; id < 2 * physical + 4; id++)); do
    devices+=(--device "/dev/davinci$id")
    visible+=("$id")
done
visibility=$(IFS=,; printf '%s' "${visible[*]}")
mkdir -p ascend
python3 -B render_owned_projection.py gate_reference.py gate_experimental.py
name="task18-engram-owned-projection-${root##*.}"
printf '%s\n' "$name" >container.name
timeout --kill-after=20 400 docker run --rm --name "$name" --runtime runc --network host --ipc host --privileged \
    "${devices[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    --label task=TASK-18 --label "task18.run=$name" \
    -e "ASCEND_RT_VISIBLE_DEVICES=$visibility" -e SGLANG_NPU_ENGRAM_GATE_CHUNK_ROWS=1024 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e ASCEND_PROCESS_LOG_PATH=/probe/ascend -v "$root:/probe" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        cd /probe
        exec python3 -Bu probe_owned_projection.py gate_reference.py gate_experimental.py
    ' >probe.stdout 2>device.log
python3 - <<'PY'
from hashlib import sha256
import json
from pathlib import Path

raw = Path("probe.stdout").read_bytes()
start = raw.index(b'{\n  "scope"')
result = json.loads(raw[start:])
assert [trial["rows"] for trial in result["cases"]] == [1025, 8192, 12288, 16384]
result["native_stdout_sha256"] = sha256(raw).hexdigest()
Path("probe.json.next").write_text(json.dumps(result, indent=2) + "\n")
PY
mv -- probe.json.next probe.json
