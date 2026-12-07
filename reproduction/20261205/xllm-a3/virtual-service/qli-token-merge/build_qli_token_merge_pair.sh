#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
variant=${2:-fenced}
variant_patch=${3:-a3_mode2_token_merge_vector_copy.patch}
[[ "$variant" =~ ^[a-z][a-z0-9-]*$ && "$variant" != original ]]
[[ "$variant_patch" =~ ^[a-zA-Z0-9_-]+\.patch$ ]]
cd "$stage"
sha256sum --check --quiet inputs.sha256
exec {guard}>build.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >build.exit.next; mv -- build.exit.next build.exit; }
trap finish EXIT
trap 'exit 143' TERM

image=sha256:ce42d65b2403992ad2e2b06c61f4f048babb57e455cfe307b018345e36c5e98b
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
timeout --kill-after=20 1200 docker run --rm --runtime runc --network none --cpus 4 --memory 14g \
    --label task=TASK-18 --label "task18.run=${stage##*/}" \
    -e OMP_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e "QLI_BUILD_VARIANT=$variant" -e "QLI_BUILD_PATCH=$variant_patch" \
    -v "$stage:/build" --entrypoint /bin/bash "$image" -c '
        set -euo pipefail
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        ! compgen -G "/dev/davinci*"
        vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:-}
        source "$vendor/bin/set_env.bash"
        export ASCEND_CUSTOM_OPP_PATH="$vendor:${ASCEND_CUSTOM_OPP_PATH:-}"
        test -r "$vendor/op_impl/ai_core/tbe/op_tiling/liboptiling.so"
        recipe=/vllm-workspace/vllm-ascend/csrc/build/binary/ascend910_93
        op=vllm_ascend_quant_lightning_indexer_v2
        wrapper=VllmAscendQuantLightningIndexerV2
        kernel="/build/$op"
        mkdir "$kernel"
        mkdir "$kernel/out"
        cp "$recipe/src/$op/$wrapper.py" "$kernel/"
        cp -r "$recipe/src/$op/op_kernel" "$kernel/"
        source_dir="$kernel/op_kernel/arch22"
        printf "%s  %s\n" fcddf4e682e5c742f1190dbe673da909bcdf745dbd6dc1cb66f700fa9b41b8a8 \
            "$source_dir/quant_lightning_indexer_v2_service_vector_arch22.h" \
            3fcfa7a0f8ace8f4197e4e295992e0c93ba167e9421bcb9cea55f42a3c8ced29 \
            "$source_dir/quant_lightning_indexer_v2_vector.h" | sha256sum --check --quiet
        patch -s -d "$source_dir" --fuzz=0 -p0 < /build/a3_mode2_mask.patch
        for arm in original "$QLI_BUILD_VARIANT"; do
            if [[ "$arm" == "$QLI_BUILD_VARIANT" ]]; then
                patch -s -d "$source_dir" --fuzz=0 -p0 < "/build/$QLI_BUILD_PATCH"
            fi
            sha256sum "$source_dir/quant_lightning_indexer_v2_service_vector_arch22.h" >"/build/$arm.header.sha256"
            bash "$recipe/gen/$wrapper-$op-0.sh" --kernel-src="$kernel/op_kernel" \
                "$kernel/$wrapper.py" "$kernel/out" >"/build/$arm.compile.log" 2>&1
            test -s "$kernel/out/${wrapper}_a62e5e790e85f062badac26da8b8fd96.o"
            test -s "$kernel/out/${wrapper}_a62e5e790e85f062badac26da8b8fd96.json"
            mv -- "$kernel/out" "/build/$arm"
            mkdir "$kernel/out"
            (cd "/build/$arm" && sha256sum -- "$wrapper"*.o "$wrapper"*.json) >"/build/$arm.artifacts.sha256"
        done
    '
