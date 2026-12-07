#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
pool=$(realpath -- "${1:?Shared device lock directory is required}")
mode=${2:-primary}
[[ "$mode" == primary || "$mode" == peer ]]
if [[ "$mode" == primary ]]; then
  deadline=$((SECONDS + 120000))
  for phase in vllm-reference-observer-retry deepinfer-pr285-single-full-python-retry sglang-two-donor-formal-full-python-retry; do
    until [[ -s "log/$phase.exit" ]]; do
      ((SECONDS < deadline)) || exit 75
      sleep 45
    done
  done
else
  [[ -n "${TASK18_LEGACY_NPU_LOCK_DIR:-}" ]]
fi

image=sha256:034b1c5d5469c89677ab8540134ba3a101fca05f2839e27748e57ee6bddcd4aa
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
candidate=$(cat reference-images/xllm-official-a3-cann9.3/source-staged.txt)
[[ "$candidate" == "$root/xllm-a3-cann93-source."* && -s "$candidate/vendor-ready.txt" ]]
[[ -s log/xllm-official-a3-image-preflight.json && -s "$candidate/replay-hc-source.sha256" ]]
sha256sum -c "$candidate/replay-hc-source.sha256"
grep -F 'deepseek_v41_engram.py' "$candidate/model-source.sha256" | sha256sum -c
if git -C "$candidate" apply --reverse --check "$root/xllm-cann93-explicit-build-platform.patch" 2>/dev/null; then
  git -C "$candidate" apply --reverse "$root/xllm-cann93-explicit-build-platform.patch"
fi
opapi_patch="$root/cann91-cust-opapi-include.patch"
if git -C "$candidate" apply --check "$opapi_patch" 2>/dev/null; then
  git -C "$candidate" apply "$opapi_patch"
else
  git -C "$candidate" apply --reverse --check "$opapi_patch"
fi
git -C "$candidate" diff --check

registry=reference-images/xllm-official-a3-cann9.3
if [[ "$mode" == primary && -s log/xllm-cann93-peer-package.pid ]]; then
  fetch_pid=$(cat log/xllm-cann93-peer-package.pid)
  if [[ "$fetch_pid" =~ ^[0-9]+$ && -r /proc/$fetch_pid/cmdline ]] &&
     tr '\0' '\n' <"/proc/$fetch_pid/cmdline" | grep -Fq 'fetch_xllm_cann93_peer_package.sh'; then
    while [[ ! -s log/xllm-cann93-peer-package.exit && -r /proc/$fetch_pid/cmdline ]]; do
      cmdline=$(tr '\0' '\n' <"/proc/$fetch_pid/cmdline" 2>/dev/null) || break
      [[ "$cmdline" == *fetch_xllm_cann93_peer_package.sh* ]] || break
      sleep 20
    done
  fi
fi
if [[ "$mode" == primary && -s "$registry/peer-package-ready.txt" ]]; then
  staged=$(cat "$registry/peer-package-ready.txt")
  [[ "$staged" == "$root/$registry/peer-package."* && -x "$staged/package/xllm/xllm" ]]
  [[ $(cat "$staged/source-head.txt") == "$(git -C "$candidate" rev-parse HEAD)" ]]
  [[ $(cat "$staged/image-id.txt") == "$image" ]]
  (cd -- "$staged/package" && sha256sum -c --quiet ../package-files.sha256)
  [[ $(sha256sum "$staged/package/xllm/python/models/deepseek_v41.py" | cut -d ' ' -f 1) == $(cut -d ' ' -f 1 "$candidate/replay-hc-source.sha256") ]]
  reuse="$candidate/build/lib.linux-aarch64-$(basename -- "$staged")"
  if [[ ! -d "$reuse" ]]; then
    pending=$(mktemp -d "$candidate/build/.peer-package.XXXXXX")
    cp -a -- "$staged/package/." "$pending/"
    mv -T -- "$pending" "$reuse"
  fi
  (cd -- "$reuse" && sha256sum -c --quiet "$staged/package-files.sha256")
  sha256sum "$reuse/xllm/xllm" >"$candidate/cann93-build.sha256"
  printf '%s\n' "$reuse" >"$registry/package-ready.txt"
  printf 'Verified peer build package is ready for the same-node benchmark\n'
  exit 0
fi

source "$root/acquire_910c_node.sh"
device_scope=full
physical=0
device_options=(--runtime runc --privileged -e ASCEND_RT_VISIBLE_DEVICES=0)
if [[ "$mode" == peer ]]; then
  device_scope=physical-device
  physical=${TASK18_XLLM_BUILD_PHYSICAL_DEVICE:-0}
  [[ "$physical" =~ ^[0-7]$ ]]
  logical=$((2 * physical))
  device_options=(--runtime ascend --security-opt seccomp=unconfined -e "ASCEND_VISIBLE_DEVICES=$logical")
fi
acquire_910c_node "$pool" "$candidate/npu-before-build.txt" 2700 "$device_scope" "$physical"
docker run --rm --network host --ipc private --shm-size 8g "${device_options[@]}" --cap-add IPC_LOCK \
  --cpus 12 --memory 72g --label task=TASK-18 \
  -e "TASK18_XLLM_BUILD_MODE=$mode" \
  -e "TASK18_XLLM_BUILD_ROOT=$root" \
  -e MAX_JOBS=8 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e http_proxy -e https_proxy -e no_proxy -e NO_PROXY \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e VCPKG_MAX_CONCURRENCY=8 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$root:$root:ro" -v "$candidate:$candidate" -w "$candidate" \
  --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    test -r /usr/local/Ascend/ascend-toolkit/latest/include/op_common/log/log.h
    python3 -B "$TASK18_XLLM_BUILD_ROOT/isolate_xllm_cann93_op_registry.py" "$PWD/cann93-op-registry-repair.json"
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ "$TASK18_XLLM_BUILD_MODE" == peer ]]; then
      python3 -c "import acl, torch, torch_npu; soc = acl.get_soc_name(); print(soc, torch.npu.device_count()); assert soc and soc.startswith(\"Ascend910_93\") and torch.npu.device_count() == 1"
    fi
    python3 setup.py build --device npu --tilelang-jobs 8
  '

mapfile -t packages < <(find "$candidate/build" -maxdepth 1 -type d -name 'lib.linux-aarch64-*' ! -name 'lib.linux-aarch64-peer-package.*' -print)
[[ ${#packages[@]} == 1 && -x "${packages[0]}/xllm/xllm" ]]
sha256sum "${packages[0]}/xllm/xllm" > "$candidate/cann93-build.sha256"
printf '%s\n' "${packages[0]}" > reference-images/xllm-official-a3-cann9.3/package-ready.txt
