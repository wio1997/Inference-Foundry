#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
deadline=$((SECONDS + 120000))
for phase in vllm-reference-observer-retry deepinfer-pr285-single-wheel-lock-retry sglang-two-donor-formal-wheel-lock-retry; do
  until [[ -s "log/$phase.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 45
  done
done

image=sha256:034b1c5d5469c89677ab8540134ba3a101fca05f2839e27748e57ee6bddcd4aa
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
candidate=$(cat reference-images/xllm-official-a3-cann9.3/source-staged.txt)
[[ "$candidate" == "$root/xllm-a3-cann93-source."* && -s "$candidate/vendor-ready.txt" ]]
[[ -s log/xllm-official-a3-image-preflight.json && -s "$candidate/replay-hc-source.sha256" ]]
sha256sum -c "$candidate/replay-hc-source.sha256"
grep -F 'deepseek_v41_engram.py' "$candidate/model-source.sha256" | sha256sum -c
if ! git -C "$candidate" apply --reverse --check "$root/xllm-cann93-explicit-build-platform.patch" 2>/dev/null; then
  git -C "$candidate" apply --check "$root/xllm-cann93-explicit-build-platform.patch"
  git -C "$candidate" apply "$root/xllm-cann93-explicit-build-platform.patch"
fi
git -C "$candidate" diff --check

docker run --rm --runtime runc --network host --cpus 12 --memory 72g --label task=TASK-18 \
  --security-opt seccomp=unconfined -e MAX_JOBS=8 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e http_proxy -e https_proxy -e no_proxy -e NO_PROXY \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e VCPKG_MAX_CONCURRENCY=8 -e XLLM_ASCEND_BUILD_PLATFORM=a3 \
  -v "$root:$root:ro" -v "$candidate:$candidate" -w "$candidate" \
  --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    python3 setup.py build --device npu --tilelang-jobs 8
  '

mapfile -t packages < <(find "$candidate/build" -maxdepth 1 -type d -name 'lib.linux-aarch64-*' -print)
[[ ${#packages[@]} == 1 && -x "${packages[0]}/xllm/xllm" ]]
sha256sum "${packages[0]}/xllm/xllm" > "$candidate/cann93-build.sha256"
printf '%s\n' "${packages[0]}" > reference-images/xllm-official-a3-cann9.3/package-ready.txt
