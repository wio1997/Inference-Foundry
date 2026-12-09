#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
cann93=$(realpath -e -- "$2")
runtime=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$5")
cd -- "$stage"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >probe.exit.next
    mv -f probe.exit.next probe.exit
}
trap finish EXIT
sha256sum --check --strict upload.sha256
[[ $(cat "$cann93/preflight.exit") == 0 ]]
read -r derived arch <"$cann93/candidate-image.txt"
[[ "$derived" =~ ^sha256:[a-f0-9]{64}$ && "$arch" == arm64 ]]
provider=/task/continuation_G58_provider_isolation_20261115/provider4/custom_transformer
binding=/task/continuation_G57_binding_isolation_20261115/build/sglang_dsv41_fused_hidden.so
printf '%s\n' \
    "5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea  $runtime/${provider#/task/}/op_api/lib/libcust_opapi.so" \
    "c770f93b60054c0f10313f158a51f4e807c84a8ad39f78cbbfb9e16fa029db18  $runtime/${binding#/task/}" |
    tee provider-binaries.sha256 | sha256sum --check --strict
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/device-ownership-before.txt" 1200 full
[[ -z $(ss -Hl 'sport = :29597') ]]

for mode in cann92-inherited cann93-inherited cann93-explicit cann93-bounded; do
    image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
    toolkit=/usr/local/Ascend/cann-9.2.0
    mask=()
    if [[ "$mode" != cann92-inherited ]]; then
        image=$derived
        toolkit=/usr/local/Ascend/cann-9.3.0.P256
        mask=(--tmpfs /usr/local/Ascend/cann-9.2.0:ro)
    fi
    capacity=196608
    if [[ "$mode" == cann93-bounded ]]; then
        capacity=2304
    fi
    dir="$stage/$mode"
    mkdir "$dir"
    printf '%s\n' "$mode" >probe.phase
    name="task18-fuseep-cann-${stage##*.}-$mode"
    status=0
    timeout --kill-after=15 300 docker run --rm --name "$name" --label task=TASK-18 \
        --label "task18.run=$name" --runtime runc --privileged --network host --cpus 24 --memory 48g "${mask[@]}" \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$runtime:/task:ro" -v "$stage:/probe:ro" \
        -v "$dir:/output" -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
        -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=120 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
        --entrypoint /bin/bash "$image" -c '
            set -e
            toolkit=$1 mode=$2 provider=$3 binding=$4 capacity=$5
            source "$toolkit/set_env.sh"
            for f in "$toolkit/opp/vendors/"{customize,custom_transformer}/bin/set_env.bash; do
                if [[ -f "$f" ]]; then source "$f"; fi
            done
            export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
            export ASCEND_CUSTOM_OPP_PATH=/task/compat/vendor_strict_host_g2:${ASCEND_CUSTOM_OPP_PATH:-}
            if [[ "$mode" == cann93-explicit || "$mode" == cann93-bounded ]]; then
                export ASCEND_CUSTOM_OPP_PATH="$provider:$ASCEND_CUSTOM_OPP_PATH"
            fi
            export SGLANG_DSV41_FUSED_MOE_OPAPI="$provider/op_api/lib/libcust_opapi.so"
            exec python3 -B -m torch.distributed.run --nproc-per-node=16 --master-addr=127.0.0.1 --master-port=29597 \
                /probe/probe_legacy_fuseep_cann_workspace.py "$binding" "$SGLANG_DSV41_FUSED_MOE_OPAPI" "$capacity" /output
        ' fuseep-probe "$toolkit" "$mode" "$provider" "$binding" "$capacity" >"$dir/device.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$dir/device.exit"
    if [[ "$status" != 0 ]]; then
        if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}}' "$name" 2>/dev/null || true) == "$name" ]]; then
            docker stop --time 20 "$name" >/dev/null 2>&1 || exit "$status"
        fi
        [[ "$mode" != cann92-inherited ]] || exit "$status"
    fi
done
printf 'complete\n' >probe.phase
