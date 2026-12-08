#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$3")
physical=$4
scope=${5:-physical-device}
[[ "$physical" =~ ^[0-7]$ ]]
[[ "$scope" == physical-device || "$scope" == full ]]
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
python3 -B prepare_swa_runtime_table.py original runtime_table
source ./acquire_910c_node.sh
logical=$((2 * physical))
if [[ "$scope" == full ]]; then
    acquire_910c_node "$pool" "$stage/npu-before.txt" 1200
    devices=(--privileged --cap-add IPC_LOCK)
else
    acquire_910c_node "$pool" "$stage/npu-before.txt" 1200 physical-device "$physical"
    devices=(--device "/dev/davinci$logical" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
fi
printf '%s %s\n' "$physical" "$logical" >device-selection.txt
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

timeout --kill-after=20 900 docker run --rm --runtime runc --network none --cpus 4 --memory 16g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label "task18.run=${stage##*/}" \
    "${devices[@]}" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -e "ASCEND_VISIBLE_DEVICES=$logical" -e "ASCEND_RT_VISIBLE_DEVICES=$logical" -e TRITON_ASCEND_ARCH=Ascend910_9382 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e ASCEND_PROCESS_LOG_PATH=/probe/ascend -v "$stage:/probe" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        cd /probe
        for arm in original runtime_table; do
            TRITON_CACHE_DIR="/probe/cache-$arm" python3 -Bu probe_swa_runtime_table.py "$arm" >"$arm.json"
        done
    ' >probe.log 2>&1
python3 -B - <<'PY' >comparison.json
from collections import Counter
import json
from pathlib import Path

out = {}
for arm in ("original", "runtime_table"):
    d = json.loads(Path(f"{arm}.json").read_bytes())
    assert (d["pack_cases"], d["private_metadata_cases"]) == (5, 10)
    assert all(case["exact"] for case in d["cases"])
    d["compiled_device_binaries"] = dict(Counter(p.name for p in Path(f"cache-{arm}").rglob("*.npubin")))
    out[arm] = d
print(json.dumps(out, indent=2))
PY
