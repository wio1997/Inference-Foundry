#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
mode=${2:-full}
[[ "$mode" = full || "$mode" = host-only ]]
cd -- "$stage"
sha256sum --check --quiet source.sha256
if [[ "$mode" = host-only ]]; then
    test -s completed-device.sha256
    sha256sum --check --quiet completed-device.sha256
fi
exec {guard}>provider-build.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >provider-build.exit.next
    mv -f provider-build.exit.next provider-build.exit
}
trap finish EXIT
trap 'exit 143' TERM

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
timeout --kill-after=35 3600 docker run --rm --runtime runc --network none --security-opt seccomp=unconfined \
    --cpus 6 --memory 24g --label task=TASK-18 --label "task18.run=${stage##*/}" \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -v "$stage:/work" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.3.0/set_env.sh
        cmake -S /work/source -B /work/build -DCMAKE_BUILD_TYPE=Release \
            -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.3.0 -DASCEND_COMPUTE_UNIT=ascend910_93
        if [[ "$1" = full ]]; then
            cmake --build /work/build --target binary --parallel 4
        fi
        cmake --build /work/build --target all --parallel 4
        cmake --install /work/build --prefix /work/install
    ' provider-build "$mode" >provider-build.log 2>&1
if [[ "$mode" = host-only ]]; then
    sha256sum --check --quiet completed-device.sha256
fi
vendors=install/packages/vendors
api="$vendors/xllm_kernel/op_api/lib/libcust_opapi.so"
nm -D --defined-only "$api" | awk '{print $3}' >provider-api-symbols.txt
for op in QuantLightningIndexerV2Va QuantLightningIndexerV2MetadataVa SparseFlashMla SparseFlashMlaMetadata; do
    grep -Fxq "aclnnXllmKernel$op" provider-api-symbols.txt
    grep -Fxq "aclnnXllmKernel${op}GetWorkspaceSize" provider-api-symbols.txt
done
find "$vendors" -type f -print0 | sort -z | xargs -0 sha256sum >provider.sha256
test -s "$vendors/xllm_kernel_math/op_impl/cpu/config/cust_aicpu_kernel.json"
