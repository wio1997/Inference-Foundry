#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e "$1")
package=$(realpath -e "$2")
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
cd "$work"
exec {guard}>build.lock
flock -n "$guard"
[[ ! -e build.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >build.exit.next
    mv -f build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
name="task18-compact-sglang-binding-$(basename "$work" | cut -d. -f2)"
timeout --kill-after=30 900 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=2 --memory=8g \
    -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$work:/work" -v "$package:/candidate:ro" -w /work --entrypoint python3 "$image" \
    -B /work/clone3_compat_exec.py /bin/bash -ec '
        set -euo pipefail
        test -z "$(compgen -G "/dev/davinci*" || true)"
        set +u
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        set -u
        printf "%s  %s\n" 8a83bf982f37bb70825df71a9709fa90ea9f4447fb3c099e1d720a439d88bad6 glog-0.6.0.tar.gz \
            | sha256sum --check --strict --quiet -
        tar -xzf glog-0.6.0.tar.gz
        cmake -G Ninja -S glog-0.6.0 -B build-glog \
            -DCMAKE_INSTALL_PREFIX=/work/static-logging -DCMAKE_INSTALL_LIBDIR=lib \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
            -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DWITH_GFLAGS=OFF -DWITH_UNWIND=OFF >glog.configure.log 2>&1
        cmake --build build-glog --target install --parallel 2 >glog.compile.log 2>&1
        python3 -B build_dispatch_probe_binding.py /work --static-logging /work/static-logging \
            --receipt binding-build.json
        python3 -B check_dispatch_binding_in_sglang.py /work /candidate/packages/vendors/task18_xllm_compact \
            --receipt sglang92-binding-verified.json
    '
