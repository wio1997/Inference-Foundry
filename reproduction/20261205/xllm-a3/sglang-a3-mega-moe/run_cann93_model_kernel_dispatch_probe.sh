#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
prepared=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$5")
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >kernel.exit.next
    mv -f kernel.exit.next kernel.exit
}
trap finish EXIT
sha256sum --check --strict upload.sha256
[[ $(cat "$prepared/preflight.exit") == 0 ]]
read -r image arch <"$prepared/candidate-image.txt"
[[ "$image" =~ ^sha256:[a-f0-9]{64}$ && "$arch" == arm64 ]]
python3 -B prepare_cann93_model_kernel_dispatch.py "$reference/runtime/compat/runtime/g31/sdk" sdk
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/device-ownership-before.txt" 1200 full
mkdir -p "$stage/extensions"
lib=/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/operators
printf 'checking-cann93-rope-mhc-and-router\n' >kernel.phase
timeout --kill-after=20 360 docker run --rm --runtime runc --privileged --network none --cpus 6 --memory 24g \
    --label task=TASK-18 --security-opt seccomp=unconfined \
    --tmpfs /usr/local/Ascend/cann-9.2.0:ro \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$reference/runtime:/task:ro" -v "$stage:/work" \
    -v "$stage/sdk/inplace_partial_rotary_mul.py:$lib/rope/inplace_partial_rotary_mul.py:ro" \
    -v "$stage/sdk/mhc_post_dpskv4.py:$lib/hyper_conn/mhc_post_dpskv4.py:ro" \
    -v "$stage/sdk/moe_gating_top_k.py:$lib/moe/moe_gating_top_k.py:ro" \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e MAX_JOBS=2 -e TORCH_EXTENSIONS_DIR=/work/extensions \
    -e SGLANG_NPU_V41_A3_COMPAT=1 \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.3.0.P256/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
        export PYTHONPATH=/work:/task/compat/runtime/g31:${PYTHONPATH:-}
        export ASCEND_CUSTOM_OPP_PATH=/task/compat/vendor_strict_host_g2:${ASCEND_CUSTOM_OPP_PATH:-}
        exec python3 -B /work/probe_cann93_model_kernel_dispatch.py
    ' >kernel.stdout 2>kernel.log
printf 'cann93-rope-mhc-and-router-passed\n' >kernel.phase
