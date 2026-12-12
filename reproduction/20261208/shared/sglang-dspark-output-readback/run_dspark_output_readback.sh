#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
pool=$(realpath -e -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$3")
probe=${4:-probe_dspark_output_readback.py}
case "$probe" in
    probe_dspark_output_readback.py|probe_dspark_graph_readback_lease.py|probe_dspark_sequence_length_readback.py|probe_dspark_slot_length_fence.py|probe_dspark_slot_readback_integration.py) ;;
    *) exit 64 ;;
esac
cd "$job"
exec {lease}>probe.lock
flock -n "$lease"
[[ ! -e probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$job/npu-before.txt" 90 physical-device 0
name="task18-sglang-output-d2h-${job##*.}"
printf '%s\n' "$name" >container.name
timeout --kill-after=20 300 docker run --rm --pull=never --name "$name" --label task=TASK-18 --label "task18.run=$name" \
    --runtime ascend --network none --cpus=3 --memory=8g --ulimit core=0:0 \
    -e ASCEND_VISIBLE_DEVICES=0 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -v "$job:/test" -w /test --entrypoint /bin/bash \
    sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 -lc '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export PYTHONPATH=/sgl-workspace/sglang/python:${PYTHONPATH:-}
        exec python3 -B "/test/$1"
    ' readback-probe "$probe" >probe.log 2>&1
