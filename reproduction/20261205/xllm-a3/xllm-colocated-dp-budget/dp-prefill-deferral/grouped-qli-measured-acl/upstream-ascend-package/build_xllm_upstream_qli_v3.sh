#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
reference=$(realpath -- "$2")
cd "$stage"
exec {lock}>build.lock
flock -n "$lock"
finish() { local status=$?; printf '%s\n' "$status" >build.exit.next; mv -- build.exit.next build.exit; }
trap finish EXIT
trap 'exit 143' TERM

base=2437a395e2840fe7bed127babf34f5817d3fe5d6
package=169c53edda45f77821d510711ec5b5ece581b70d
pto=781ac0eb2e4d31e0bc2ab953bca9f9036bec7528
catlass=1483c7d245b200c62571a4130e24453bc81c31ed
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
expected_ascendc_tree=72f59fb5cc2325d6140e6d6cc70e3e67773c5d43
[[ $(git -C "$reference" rev-parse HEAD) == "$base" ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

mkdir -p source
ascendc=xllm-kernel/csrc/ascendc
if [[ -s ascendc-source-delta.patch.gz ]]; then
    printf '%s  %s\n' f9e0c99cef3535e8400f62e5a01145d1c2e4948aa43e666ed1241363b17271ef \
        ascendc-source-delta.patch.gz | sha256sum --check --quiet
    git clone --shared --no-checkout "$reference" staging-git
    git -C staging-git read-tree "$base"
    gzip -dc ascendc-source-delta.patch.gz | git -C staging-git apply --cached
    tree=$(git -C staging-git write-tree)
    actual_tree=$(git -C staging-git rev-parse "$tree:$ascendc")
    git -C staging-git archive "$tree" -- "$ascendc" | tar -xf - -C source
else
    curl -fLsS --connect-timeout 10 --max-time 240 \
        "https://codeload.github.com/xLLM-AI/xllm/tar.gz/$package" -o upstream.tar.gz
    tar -xzf upstream.tar.gz --strip-components=1 -C source "xllm-$package/$ascendc"
    # The intervening Fabric commit is outside the selected package changes.
    git -C "$reference" archive "$base" -- "$ascendc/fabric_block_copy/block_transfer.cpp" \
        "$ascendc/fabric_block_copy/block_transfer.h" "$ascendc/fabric_block_copy/torch_adapter.cpp" |
        tar -xf - -C source
    git -C source init --quiet --object-format=sha1
    git -C source -c core.autocrlf=false -c core.filemode=true add -f -- "$ascendc"
    actual_tree=$(git -C source write-tree --prefix="$ascendc/")
fi
[[ "$actual_tree" == "$expected_ascendc_tree" ]]
printf '%s\n' "$actual_tree" >ascendc-tree.sha
for dependency in "pto-isa:$pto" "catlass:$catlass"; do
    name=${dependency%:*}
    revision=${dependency#*:}
    vendor="xllm-kernel/third_party/$name"
    mkdir -p "source/$vendor"
    git -C "$reference/$vendor" archive "$revision" | tar -xf - -C "source/$vendor"
    printf '%s\n' "$revision" >"$name.sha"
done
test -s source/xllm-kernel/third_party/pto-isa/include/pto/pto-inst.hpp
test -s source/xllm-kernel/third_party/catlass/include/catlass/catlass.hpp

timeout --kill-after=30 2700 docker run --rm --runtime runc --network none --cpus 12 --memory 48g \
    --label task=TASK-18 --label task18.run=upstream-qli-v3-build \
    --security-opt seccomp=unconfined --ulimit core=0:0 \
    -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e OMP_NUM_THREADS=1 -e CCACHE_DISABLE=1 -v "$stage:/work" \
    --entrypoint /bin/bash "$image" -c '
        set -eo pipefail
        cd /work
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        cmake -S source/xllm-kernel/csrc/ascendc -B build -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_PREFIX_PATH="$site/torch/share/cmake" -DTORCH_NPU_ROOT="$site/torch_npu" \
            -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
            -DASCEND_COMPUTE_UNIT=ascend910_93 >configure.log 2>&1
        printf "0\n" >configure.exit
        cmake --build build --target XllmKernelQuantLightningIndexerV3Va_ascend910_93 --parallel 10 \
            >device-compile.log 2>&1
        printf "0\n" >device-compile.exit
        cmake --build build --target xllm_kernel_ascendc_cust_opapi xllm_kernel_aicpu --parallel 10 \
            >opapi-compile.log 2>&1
        printf "0\n" >opapi-compile.exit
        mapfile -t libraries < <(find build -type f -name libcust_opapi.so -print)
        test "${#libraries[@]}" = 1
        readelf --wide --dyn-syms "${libraries[0]}" >opapi-symbols.txt
        grep -E " aclnnXllmKernelQuantLightningIndexerV3Va(GetWorkspaceSize)?$" opapi-symbols.txt >v3-symbols.txt
        test "$(wc -l <v3-symbols.txt)" = 2
        test -s build/libmath_aicpu_kernels.so
        sha256sum "${libraries[0]}" build/libmath_aicpu_kernels.so >operator-libraries.sha256
    ' >container.log 2>&1
