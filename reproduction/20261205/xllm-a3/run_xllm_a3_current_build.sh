#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_stage=$(realpath -- "${1:?Verified current source directory is required}")
image_stage=$(realpath -- "${2:?Verified current image directory is required}")
pool=$(realpath -- "${3:?Shared device lock directory is required}")
scope=${4:-physical-device}
physical=${5:-0}
[[ "$scope" == full || "$scope" == physical-device ]]
[[ "$physical" =~ ^[0-7]$ ]]

revision=2437a395e2840fe7bed127babf34f5817d3fe5d6
tree=a48758177f34c8e115c85f0b1ce8b4ddb24729e5
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
source_path="$source_stage/source"
[[ $(cat "$source_stage/source-ready.txt") == "$revision $tree" ]]
[[ $(cat "$image_stage/image-ready.txt") == "$image" ]]
[[ $(git -C "$source_path" rev-parse HEAD) == "$revision" ]]
[[ $(git -C "$source_path" rev-parse 'HEAD^{tree}') == "$tree" ]]
cmp -- <(git -C "$source_path" diff --binary) "$source_stage/applied-overlay.patch"
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
[[ ! -s "$source_stage/package-ready.txt" ]]

resume_env=()
if [[ -s "$source_stage/rust-cargo-home.txt" ]]; then
  cargo_home=$(realpath -- "$(cat "$source_stage/rust-cargo-home.txt")")
  [[ "$cargo_home" == "$source_path/build/task18-cargo-offline."*"/home" && -s "$cargo_home/config.toml" ]]
  resume_env+=(-e "CARGO_HOME=$cargo_home" -e CARGO_NET_OFFLINE=true -e CARGO_BUILD_JOBS=8)
fi
if [[ -s "$source_stage/mooncake-go-cache.txt" ]]; then
  go_cache=$(realpath -- "$(cat "$source_stage/mooncake-go-cache.txt")")
  [[ "$go_cache" == "$source_path/build/task18-go."* && -d "$go_cache/proxy" ]]
  resume_env+=(-e "GOPROXY=file://$go_cache/proxy" -e "GOMODCACHE=$go_cache/modules"
    -e "GOCACHE=$go_cache/build-cache" -e GOTOOLCHAIN=local)
fi
if [[ -n "${TASK18_XLLM_NATIVE_RESUME_LOG:-}" ]]; then
  resume_log=$(realpath -- "$TASK18_XLLM_NATIVE_RESUME_LOG")
  [[ -s "$source_stage/rust-cargo-home.txt" && -s "$source_stage/recorded-kernel-hashes.json" ]]
  [[ "$resume_log" == "${source_stage%/source-input}/current-native-build."*".log" ]]
  resume_env+=(-e TASK18_XLLM_RESUME_CMAKE=1
    -v "$root/resume_native_build.py:/task18-resume.py:ro"
    -v "$resume_log:/task18-retry.log:ro"
    -v "$source_stage/recorded-kernel-hashes.json:/task18-recorded-kernel.json:ro")
fi

exec {build_fd}>"$source_stage/build.lock"
flock -n "$build_fd"
source "$root/acquire_910c_node.sh"
acquire_910c_node "$pool" "$source_stage/npu-before-build.txt" 2700 "$scope" "$physical"
logical=$((2 * physical))
docker run --rm --runtime ascend --security-opt seccomp=unconfined --network host \
  --ipc private --shm-size 8g --cap-add IPC_LOCK --cpus 12 --memory 72g --label task=TASK-18 \
  -e "ASCEND_VISIBLE_DEVICES=$logical" -e ASCEND_COMPUTE_UNIT=ascend910_93 \
  -e MAX_JOBS=8 -e VCPKG_MAX_CONCURRENCY=8 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 "${resume_env[@]}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$source_path:$source_path" -w "$source_path" --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # The image entrypoint sets these paths for native Triton subprocesses.
    python_site=$(python3 -c '"'"'import sysconfig; print(sysconfig.get_path("purelib"))'"'"')
    export LD_LIBRARY_PATH="$python_site/torch/lib:$python_site/torch_npu/lib:$LD_LIBRARY_PATH"
    python3 -c '"'"'import torch, torch_npu; from scripts.build_support.utils import get_ascend_platform; assert get_ascend_platform() == "a3" and torch.npu.device_count() == 1'"'"'
    if [[ "${TASK18_XLLM_RESUME_CMAKE:-0}" == 1 ]]; then
      python3 /task18-resume.py /task18-retry.log --recorded-kernel-hashes /task18-recorded-kernel.json
    else
      python3 setup.py build --device npu --tilelang-jobs 8
    fi
  '
mapfile -t packages < <(find "$source_path/build" -maxdepth 1 -type d -name 'lib.linux-aarch64-*' -print)
[[ ${#packages[@]} == 1 && -x "${packages[0]}/xllm/xllm" ]]
[[ -d "${packages[0]}/xllm_kernel/ascendc_opp/xllm_kernel" ]]
sha256sum "${packages[0]}/xllm/xllm" "${packages[0]}/xllm/python/models/deepseek_v41.py" \
  "${packages[0]}/xllm/python/models/deepseek_v41_engram.py" >"$source_stage/current-build.sha256"
printf '%s\n' "${packages[0]}" >"$source_stage/package-ready.txt.next"
mv -f "$source_stage/package-ready.txt.next" "$source_stage/package-ready.txt"
