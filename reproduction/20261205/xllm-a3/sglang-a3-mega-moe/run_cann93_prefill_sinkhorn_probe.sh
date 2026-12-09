#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
image_receipt=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$5")
cd -- "$stage"
trap 'status=$?; printf "%s\n" "$status" >probe.exit.next; mv -f -- probe.exit.next probe.exit' EXIT
sha256sum --check --strict upload.sha256
[[ $(cat "$image_receipt/preflight.exit") == 0 ]]
read -r image arch <"$image_receipt/candidate-image.txt"
[[ "$image" =~ ^sha256:[a-f0-9]{64}$ && "$arch" == arm64 ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/device-ownership-before.txt" 1200 full
mkdir -- "$stage/witness"

timeout --kill-after=20 360 docker run --rm --runtime runc --privileged --network none --cpus 6 --memory 24g \
    --label task=TASK-18 --security-opt seccomp=unconfined \
    --tmpfs /usr/local/Ascend/cann-9.2.0:ro \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$reference/runtime:/task:ro" -v "$stage:/work" \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e TRITON_CACHE_DIR=/work/triton \
    -e GLOO_SOCKET_IFNAME=lo \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.3.0.P256/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        exec python3 -B /work/probe_cann93_prefill_sinkhorn.py \
            /task/compat/runtime/g31/native/sglang/kernels/ops/layernorm/mhc.py
    ' >probe.stdout 2>probe.stderr
