#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Verified PR source and build dependency directory required}")
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
revision=583d5e69182c2958107360246f6301bc94045c0d
tree=874c35959cdcfbf8c838a9739dd833414cf5948b
glog_sha=8a83bf982f37bb70825df71a9709fa90ea9f4447fb3c099e1d720a439d88bad6
[[ $(git -C "$stage/source" rev-parse HEAD 'HEAD^{tree}') == "$revision"$'\n'"$tree" ]]
[[ -z $(git -C "$stage/source" status --porcelain --untracked-files=no) ]]
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
[[ -d "$stage/caches/vcpkg_installed/arm64-linux" ]]
[[ -d "$stage/caches/cargo/vendor" && -s "$stage/caches/cargo/home/config.toml" ]]
[[ -d "$stage/caches/go/proxy" ]]
printf '%s  %s\n' "$glog_sha" "$stage/caches/glog-v0.6.0.tar.gz" | sha256sum -c -
exec {build_fd}>"$stage/engine-build.lock"
flock -n "$build_fd"
[[ ! -e "$stage/engine-build.sha256" ]]
# The sealed submodule checkouts already exist. Register them locally so the
# upstream recursive preflight can see their existing pinned revisions.
git -C "$stage/source" submodule init
git -C "$stage/source" submodule foreach --quiet --recursive 'git submodule init'

docker run --rm --runtime runc --network none --cpus 14 --memory 90g \
  --cap-drop ALL --security-opt no-new-privileges --security-opt seccomp=unconfined \
  --label task=TASK-18 -e ASCEND_COMPUTE_UNIT=ascend910_93 -e TL_PLATFORM=A3 \
  -e MAX_JOBS=10 -e VCPKG_MAX_CONCURRENCY=8 -e CARGO_BUILD_JOBS=8 -e CARGO_NET_OFFLINE=true \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e TEST_DATA_ROOT_PATH=/task18-engine/cache-tvm-data -e XDG_CACHE_HOME=/task18-engine/cache-xdg \
  -e TILELANG_CACHE_DIR=/task18-engine/cache-tilelang \
  -e TRITON_ASCEND_ARCH=Ascend910_9382 -e TRITON_CACHE_DIR=/task18-engine/cache-triton \
  -e CCACHE_DIR=/task18-engine/cache-ccache -e CARGO_HOME=/task18-engine/caches/cargo/home \
  -e GOPROXY=file:///task18-engine/caches/go/proxy -e GOMODCACHE=/task18-engine/caches/go/modules \
  -e GOCACHE=/task18-engine/caches/go/build-cache -e GOTOOLCHAIN=local \
  -v "$stage:/task18-engine" -w /task18-engine/source --entrypoint /bin/bash "$image" -lc '
    set -eo pipefail
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    test -z "$(find /dev -maxdepth 1 -name "davinci[0-9]*" -print -quit)"
    python_site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
    export LD_LIBRARY_PATH="$python_site/torch/lib:$python_site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    abi=$(python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
    archive=/task18-engine/caches/glog-v0.6.0.tar.gz
    glog=/task18-engine/caches/glog-src
    mkdir -p "$glog"
    tar -xzf "$archive" --strip-components=1 -C "$glog"
    kernel_temp=$(python3 -c "import sys, sysconfig; print(f\"temp.{sysconfig.get_platform()}-{sys.implementation.cache_tag}\")")
    cmake_dir=$(python3 -c "from scripts.build_support.utils import get_cmake_dir; print(get_cmake_dir())")
    test -e "$cmake_dir/vcpkg_installed" || ln -s ../../../caches/vcpkg_installed "$cmake_dir/vcpkg_installed"
    cmake -S xllm-kernel/cmake/glog -B "xllm-kernel/build/$kernel_temp/glog" \
      "-DFETCHCONTENT_SOURCE_DIR_GLOG=$glog" "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=$abi"
    python3 - build --device npu --tilelang-jobs 6 <<"PY"
import runpy
import sys

from scripts.build_support.utils import get_ascend_platform

# The verified build image and explicit Ascend910_93 target fix the
# architecture. Skip the hardware discovery probe on the CPU build host.
get_ascend_platform._cached_platform = "a3"
sys.argv[0] = "setup.py"
runpy.run_path("setup.py", run_name="__main__")
PY
  '
mapfile -t packages < <(find "$stage/source/build" -maxdepth 1 -type d -name 'lib.linux-aarch64-*' -print)
[[ ${#packages[@]} == 1 && -x "${packages[0]}/xllm/xllm" ]]
[[ -s "${packages[0]}/xllm_kernel/_atb.so" ]]
(
  cd "${packages[0]}"
  find xllm xllm_kernel -type f -print0 | sort -z | xargs -0 sha256sum
) >"$stage/engine-build.sha256.next"
mv "$stage/engine-build.sha256.next" "$stage/engine-build.sha256"
