#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$3")
physical=$4
cd "$stage"
exec {guard}>geometry-probe.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >geometry-device.exit.next; mv -- geometry-device.exit.next geometry-device.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet fixture.sha256
printf '%s  %s\n' \
    78b181aceeab6cc58034fd4b94f00f24bbf33d3a738a732b0352b0d06ab408ee \
    vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so \
    4c441796b746ca0bb762c5ce8dcb6b6006f82021971f064b832862fe613f2465 \
    vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so | sha256sum --check --quiet
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/npu-before.txt" 1200 physical-device "$physical"
logical=$((2 * physical))
printf '%s %s\n' "$physical" "$logical" >geometry-device-selection.txt

mkdir -p ascend-device
rc=0
for rows in 64 128 256; do
    status=0
    timeout --kill-after=15 360 docker run --rm --runtime ascend --network none --cpus 4 --memory 12g \
        --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 --label "task18.run=deepinfer-geometry-$rows" \
        -e "ASCEND_VISIBLE_DEVICES=$logical" -e DEEPINFER_ACCELERATOR=ascend -e DEEPINFER_ASCEND_DEVICE=910c \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -e ASCEND_PROCESS_LOG_PATH=/probe/ascend-device -e PYTHONPATH=/probe \
        -v "$stage:/probe" --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.2.1/set_env.sh
            vendor=/probe/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
            export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
            libraries=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(\":\".join(str(Path(find_spec(n).origin).parent / \"lib\") for n in (\"torch\", \"torch_npu\")))")
            export LD_LIBRARY_PATH="$vendor/op_api/lib:$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            cd /probe
            exec python3 -Bu probe_deepinfer_packed_query_broadcast.py original.py "geometry-$1.py" --device npu:0
        ' geometry "$rows" >"geometry-$rows-device.jsonl" 2>"geometry-$rows-device.log" || status=$?
    printf '%s\n' "$status" >"geometry-$rows-device.exit"
    (( status == 0 )) || rc=$status
done
exit "$rc"
