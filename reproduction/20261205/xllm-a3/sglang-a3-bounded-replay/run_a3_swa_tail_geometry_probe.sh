#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$3")
physical=${4:?Physical 910C device is required}
[[ "$physical" =~ ^[0-7]$ ]]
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
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/npu-before.txt" 1200 physical-device "$physical"
logical=$((2 * physical))
printf '%s %s\n' "$physical" "$logical" >device-selection.txt
mkdir -p ascend

status=0
for ratio in 0 1 2; do
    rc=0
    timeout --kill-after=20 240 docker run --rm --runtime ascend --network none --cpus 4 --memory 12g \
        --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
        --label "task18.run=${stage##*/}-$ratio" -e "ASCEND_VISIBLE_DEVICES=$logical" \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
        -e ASCEND_PROCESS_LOG_PATH=/probe/ascend -v "$stage:/probe" --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.2.0/set_env.sh
            export SGLANG_V41_CANDIDATE_VENDOR_ROOT=/probe/compat/vendor_strict_host_g2
            export SGLANG_V41_A3_OPAPI_LIBRARY="$SGLANG_V41_CANDIDATE_VENDOR_ROOT/op_api/lib/libsglang_v41_a3_opapi.so"
            export SGLANG_V41_CANDIDATE_EXTENSION=/probe/compat/candidate_build_g8/lib/_sglang_v41_a3_g4.cpython-312-aarch64-linux-gnu.so
            export ASCEND_CUSTOM_OPP_PATH="$SGLANG_V41_CANDIDATE_VENDOR_ROOT${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
            export PYTHONPATH=/probe:/probe/compat/runtime/g31:/sgl-workspace/sglang/python
            cd /probe
            python3 -Bu probe_a3_swa_tail_geometry.py
            exec python3 -Bu probe_a3_swa_tail_geometry.py --ratio "$1"
        ' probe "$ratio" >"ratio-$ratio.jsonl" 2>"ratio-$ratio.log" || rc=$?
    printf '%s\n' "$rc" >"ratio-$ratio.exit"
    ((rc == 0)) || status=$rc
done
exit "$status"
