#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
glog=$(realpath -- "$2")
cd "$stage"
exec {guard}>bridge.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >bridge.exit.next; mv -- bridge.exit.next bridge.exit; }
trap finish EXIT
trap 'exit 143' TERM
test "$(cat build.exit)" = 0
sha256sum --check --quiet vendor.sha256
test "$(cat bridge-preflight/layout-cpu.exit)" = 0
mkdir -p source/xllm-kernel/csrc/npu bridge
cp -- bridge-preflight/ascendc_api.h source/xllm-kernel/csrc/npu/
cp -- bridge-preflight/{fused_ep_bridge.cpp,compile_fused_ep_bridge.py} .
ln -sfn ../fused-ep-install/packages/vendors bridge/ascendc_opp
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
timeout --kill-after=20 900 docker run --rm --runtime runc --network none --cpus 4 --memory 16g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label task18.run=xllm-w8a8-fused-ep-bridge \
    -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e OMP_NUM_THREADS=1 -e MAX_JOBS=2 -v "$stage:/work" -v "$glog:/glog:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -eo pipefail
        cd /work
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        export ASCEND_CUSTOM_OPP_PATH="$PWD/fused-ep-install/packages/vendors/xllm_kernel"
        python3 -B compile_fused_ep_bridge.py
        python3 -B -c "import torch, torch_npu; torch.ops.load_library(\"bridge/task18_xllm_fused_ep.so\"); torch.ops.task18_xllm_fused_ep.prepare(); print(torch.ops.task18_xllm_fused_ep.dispatch.default._schema)"
    ' >bridge.log 2>&1
sha256sum bridge/task18_xllm_fused_ep.so fused_ep_bridge.cpp source/xllm-kernel/csrc/npu/ascendc_api.h >bridge.sha256
