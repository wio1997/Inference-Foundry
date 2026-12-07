#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$3")
context=${4:-1024}
[[ "$context" == 1024 || "$context" == 32784 ]]
cd "$stage"
exec {guard}>device-probe.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >device-probe.exit.next; mv -- device-probe.exit.next device-probe.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet probe-package.sha256
test "$(readlink probe-bridge/ascendc_opp)" = ../qli-v3-install/packages/vendors

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/npu-before.txt" 3600 first-physical-device 0
mkdir -p ascend-device

rc=0
for ratio in 1 2; do
    status=0
    timeout --kill-after=25 300 docker run --rm --runtime runc --network none --cpus 4 --memory 12g \
        --label task=TASK-18 --label "task18.run=xllm-qli-v3-c$ratio" \
        --security-opt seccomp=unconfined --ulimit core=0:0 \
        --device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -e ASCEND_VISIBLE_DEVICES=0 -e ASCEND_RT_VISIBLE_DEVICES=0 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -e ASCEND_PROCESS_LOG_PATH=/probe/ascend-device -v "$stage:/probe" \
        --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.3.0/set_env.sh
            vendors=/probe/qli-v3-install/packages/vendors
            export ASCEND_CUSTOM_OPP_PATH="$vendors/xllm_kernel:$vendors/xllm_kernel_math"
            python3 -B /probe/probe_qli_v3_device.py /probe/probe-bridge/qli_v3_probe.so --ratio "$1" --context "$2"
        ' qli-v3 "$ratio" "$context" >"ratio-$ratio.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"ratio-$ratio.exit"
    (( status == 0 )) || rc=$status
done
exit "$rc"
