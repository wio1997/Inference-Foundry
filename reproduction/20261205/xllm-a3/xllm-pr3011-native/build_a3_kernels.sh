#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Verified PR source and dependency directory required}")
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
glog_sha=8a83bf982f37bb70825df71a9709fa90ea9f4447fb3c099e1d720a439d88bad6
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
(
  cd "$stage"
  sha256sum --quiet -c source-export.sha256
  printf '%s  %s\n' "$glog_sha" glog-v0.6.0.tar.gz | sha256sum -c -
)
grep -Fq '874c35959cdcfbf8c838a9739dd833414cf5948b' "$stage/source-ready.json"
[[ -f "$stage/source/xllm-kernel/third_party/catlass/include/catlass/catlass.hpp" ]]
[[ -f "$stage/source/xllm-kernel/third_party/pto-isa/include/pto/pto-inst.hpp" ]]
mkdir -p "$stage/build"
exec {build_fd}>"$stage/build.lock"
flock -n "$build_fd"
[[ ! -s "$stage/kernel-build.sha256" ]]

docker run --rm --runtime runc --network none --cpus 8 --memory 48g \
  --cap-drop ALL --security-opt no-new-privileges --security-opt seccomp=unconfined \
  --label task=TASK-18 -e ASCEND_COMPUTE_UNIT=ascend910_93 \
  -e MAX_JOBS=6 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
  -e CCACHE_DIR=/task18/build/ccache \
  -v "$stage:/task18" -w /task18/source/xllm-kernel \
  --entrypoint /bin/bash "$image" -lc '
    set -eo pipefail
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    test -z "$(find /dev -maxdepth 1 -name "davinci[0-9]*" -print -quit)"
    test -d "$ATB_HOME_PATH/include"
    python_site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
    export LD_LIBRARY_PATH="$python_site/torch/lib:$python_site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    abi=$(python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
    mkdir -p /task18/build/glog-src
    tar -xzf /task18/glog-v0.6.0.tar.gz --strip-components=1 -C /task18/build/glog-src
    cmake -S cmake/glog -B /task18/build/temp/glog \
      -DFETCHCONTENT_SOURCE_DIR_GLOG=/task18/build/glog-src \
      "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=$abi"
    python3 setup.py build_ext --build-temp /task18/build/temp --build-lib /task18/build/lib
  '
test -s "$stage/build/lib/xllm_kernel/_atb.so"
test -s "$stage/build/lib/xllm_kernel/ascendc_opp/xllm_kernel/op_api/lib/libcust_opapi.so"
(
  cd "$stage"
  find build/lib/xllm_kernel -type f -print0 | sort -z | xargs -0 sha256sum
) >"$stage/kernel-build.sha256.next"
mv "$stage/kernel-build.sha256.next" "$stage/kernel-build.sha256"
