#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
cd "$job"
exec {guard}>build.lock
flock -n "$guard"
[[ ! -e build.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >build.exit.next
    mv -f -- build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
name="task18-xllm-compact-build-${job##*.}"
printf 'running-offline-cann93-build\n' >build.phase
timeout --kill-after=30 1500 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory=8g \
    -e ASCEND_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 \
    -v "$job:/work" -w /work --entrypoint python3 "$image" \
    -B /work/clone3_compat_exec.py /bin/bash -ec '
    set -euo pipefail
    test -z "$(compgen -G "/dev/davinci*" || true)"
    test "$(uname -m)" = aarch64
    cann=$ASCEND_HOME_PATH
    test -d "$cann/compiler/tikcpp/ascendc_kernel_cmake"
    printf "Architecture %s, CANN root %s\n" "$(uname -m)" "$cann"
    for arm in reference clamp10; do
        printf "%s\n" "$arm" >build-arm
        cp -a source "source-$arm"
        if [[ "$arm" == clamp10 ]]; then
            epilogue="source-$arm/dispatch_gmm_combine_decode/op_kernel/dispatch_gmm_combine_decode/epilogue/block/block_epilogue_per_token_dequant_swiglu.h"
            python3 -B prepare_xllm_w8a8_clamp10.py "$epilogue" "$epilogue.next" >clamp10-receipt.json
            mv -f "$epilogue.next" "$epilogue"
        fi
        cmake -S "source-$arm" -B "build-$arm" -DCMAKE_BUILD_TYPE=Release \
            -DASCEND_CANN_PACKAGE_PATH="$cann" -DASCEND_COMPUTE_UNIT=ascend910_93 >"$arm.configure.log" 2>&1
        cmake --build "build-$arm" --target binary all --parallel 2 >"$arm.compile.log" 2>&1
        cmake --install "build-$arm" --prefix "/work/package-$arm" >"$arm.install.log" 2>&1
        test -d "package-$arm/packages/vendors/task18_xllm_compact"
        find "package-$arm/packages/vendors/task18_xllm_compact" -type f -print0 \
            | sort -z | xargs -0 sha256sum >"$arm.output.sha256"
    done
'
printf 'cann93-packages-built\n' >build.phase
