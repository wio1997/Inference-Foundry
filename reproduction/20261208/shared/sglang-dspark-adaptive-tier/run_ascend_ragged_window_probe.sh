#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
pool=$(realpath -e "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$3")
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -e probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$job/npu-before.txt" 120 physical-device 0
name="task18-ascend-ragged-window-${job##*.}"
printf '%s\n' "$name" >container.name
timeout 300 docker run --rm --pull=never --name "$name" --label task=TASK-18 --label "task18.run=$name" \
    --runtime ascend --network none --cpus 4 --memory 8g --ulimit core=0:0 \
    -e ASCEND_VISIBLE_DEVICES=0 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e TRITON_CACHE_DIR=/test/triton \
    -v "$job:/test" -w /test --entrypoint /bin/bash \
    sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 -lc '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export PYTHONPATH=/sgl-workspace/sglang/python:${PYTHONPATH:-}
        exec python3 -B /test/probe_ascend_ragged_window.py
    ' >probe.log 2>&1
