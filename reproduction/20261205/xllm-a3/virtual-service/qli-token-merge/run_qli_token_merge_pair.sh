#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$1; root=$2; provider=$3; pool=$4; legacy=$5; physical=$6
cd "$stage"
finish() { local rc=$?; printf '%s\n' "$rc" >pair.exit.next; mv -- pair.exit.next pair.exit; }
trap finish EXIT
trap 'exit 143' TERM
source "$root/acquire_910c_node.sh"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
acquire_910c_node "$pool" npu-before.txt 600 physical-device "$physical"
mkdir -m 700 ascend-original ascend-fenced
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
aggregate=0
for arm in original fenced; do
    vendor="$provider/compat/vendor_strict_host_g2"
    [[ "$arm" == original ]] || vendor="$stage/vendor-fenced"
    rc=0
    timeout --kill-after=15 360 docker run --rm --runtime ascend --security-opt seccomp=unconfined --network none --cpus 4 --memory 9g \
      --label task=TASK-18 --label "task18.run=qli-token-merge-$arm" \
      -e "ASCEND_VISIBLE_DEVICES=$((2 * physical))" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      -e "ASCEND_PROCESS_LOG_PATH=/test/ascend-$arm" -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$stage:/test" -v "$provider:/provider:ro" -v "$vendor:/selected-vendor:ro" \
      -w /test --entrypoint /bin/bash "$image" -lc '
        set -euo pipefail
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export PYTHONPATH=/test:/provider/compat/runtime/g31:${PYTHONPATH:-}
        export SGLANG_V41_CANDIDATE_VENDOR_ROOT=/selected-vendor
        export SGLANG_V41_CANDIDATE_EXTENSION=/provider/compat/candidate_build_g8/lib/_sglang_v41_a3_g4.cpython-312-aarch64-linux-gnu.so
        export SGLANG_V41_A3_OPAPI_LIBRARY=/selected-vendor/op_api/lib/libsglang_v41_a3_opapi.so
        export ASCEND_CUSTOM_OPP_PATH=/selected-vendor:${ASCEND_CUSTOM_OPP_PATH:-}
        export LD_LIBRARY_PATH=/selected-vendor/op_api/lib:${LD_LIBRARY_PATH:-}
        exec python3 -u /test/probe_token_merge_qli.py --npu --profile
      ' >"$arm.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" >"$arm.exit"
    if (( rc != 0 )); then
        aggregate=$rc
        if ! grep -q '"valid_topk_sets_equal"' "$arm.log"; then break; fi
    fi
done
exit "$aggregate"
