#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
prior=$(realpath -- "$2")
cd "$stage"
exec {guard}>build.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >build.exit.next; mv -- build.exit.next build.exit; }
trap finish EXIT
trap 'exit 143' TERM
test "$(cat "$prior/ascendc-tree.sha")" = 72f59fb5cc2325d6140e6d6cc70e3e67773c5d43
(cd "$prior" && sha256sum --check --quiet operator-libraries.sha256)
cp -a --reflink=auto -- "$prior/source" source
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
test "$(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image")" = "$image arm64"

timeout --kill-after=30 3000 docker run --rm --runtime runc --network none --cpus 12 --memory 48g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label task18.run=xllm-w8a8-fused-ep-build \
    -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e OMP_NUM_THREADS=1 -e CCACHE_DISABLE=1 -v "$stage:/work" --entrypoint /bin/bash "$image" -c '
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
        cmake --build build --target XllmKernelDispatchFFNCombineOp_ascend910_93 --parallel 10 \
            >device-compile.log 2>&1
        printf "0\n" >device-compile.exit
        cmake --build build --target xllm_kernel_ascendc_cust_opapi xllm_kernel_ascendc_cust_op_proto \
            xllm_kernel_ascendc_cust_optiling xllm_kernel_aicpu optiling_compat gen_version_info \
            ascendc_kernels_ops_info_gen_ascend910_93 xllm_kernel_npu_supported_ops \
            modify_vendor xllm_kernel_update_so_names --parallel 10 >host-package.log 2>&1
        make -C build -f CMakeFiles/ascendc_kernels_ascendc_bin_ascend910_93_gen_ops_config.dir/build.make \
            ascendc_kernels_ascendc_bin_ascend910_93_gen_ops_config >device-index.log 2>&1
        cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -DCMAKE_INSTALL_PREFIX=/work/fused-ep-install \
            -P build/cmake_install.cmake >install.log 2>&1
        vendor=fused-ep-install/packages/vendors/xllm_kernel
        readelf --wide --dyn-syms "$vendor/op_api/lib/libcust_opapi.so" |
            grep -E " aclnnXllmKernelDispatchFFNCombine(GetWorkspaceSize)?$" >api-symbols.txt
        test "$(wc -l <api-symbols.txt)" = 2
        find "$vendor" -type f -print0 | sort -z | xargs -0 sha256sum >vendor.sha256
    ' >container.log 2>&1
