#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
glog=$(realpath -- "$2")
cd "$stage"
exec {guard}>package.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >package.exit.next; mv -- package.exit.next package.exit; }
trap finish EXIT
trap 'exit 143' TERM
test "$(cat link.exit)" = 0
sha256sum --check --quiet operator-libraries.sha256
sha256sum --check --quiet bridge-source.sha256

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
timeout --kill-after=30 1500 docker run --rm --runtime runc --network none --cpus 12 --memory 48g \
    --label task=TASK-18 --label task18.run=upstream-qli-v3-probe-package \
    --security-opt seccomp=unconfined --ulimit core=0:0 \
    -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e OMP_NUM_THREADS=1 -e MAX_JOBS=2 -v "$stage:/work" -v "$glog:/glog:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -eo pipefail
        cd /work
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        cmake --build build --target xllm_kernel_ascendc_cust_op_proto \
            xllm_kernel_ascendc_cust_optiling optiling_compat gen_version_info \
            ascendc_kernels_ops_info_gen_ascend910_93 xllm_kernel_npu_supported_ops \
            modify_vendor xllm_kernel_update_so_names \
            --parallel 10 >probe-host-targets.log 2>&1
        # This generated rule indexes the compiled V3 objects without building unrelated operators.
        make -C build -f CMakeFiles/ascendc_kernels_ascendc_bin_ascend910_93_gen_ops_config.dir/build.make \
            ascendc_kernels_ascendc_bin_ascend910_93_gen_ops_config >probe-device-index.log 2>&1
        cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -DCMAKE_INSTALL_PREFIX=/work/qli-v3-install \
            -P build/cmake_install.cmake >probe-install.log 2>&1
        target=/work/qli-v3-install/packages/vendors
        mkdir -p probe-bridge
        ln -sfn ../qli-v3-install/packages/vendors probe-bridge/ascendc_opp
        test -s "$target/xllm_kernel/op_api/lib/libcust_opapi.so"
        python3 -B ./compile_qli_v3_probe_bridge.py >probe-bridge.log 2>&1
    ' >probe-package-container.log 2>&1
test -s probe-bridge/qli_v3_probe.so
find qli-v3-install/packages/vendors -type f -print0 | sort -z | xargs -0 sha256sum >probe-package.sha256
sha256sum probe-bridge/qli_v3_probe.so >>probe-package.sha256
