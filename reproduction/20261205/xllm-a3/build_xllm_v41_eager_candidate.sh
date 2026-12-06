#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$1"
root="$PWD"
stage=$2
mode=${3:-start}
[[ "$mode" == start || "$mode" == resume ]]
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
source_dir="$root/source-input/source"
candidate="$stage/source"
work_phase=prepare
mark() { printf '%s %s\n' "$(date -Iseconds)" "$1" >"$stage/phase.next"; mv -f -- "$stage/phase.next" "$stage/phase"; }
finish() {
    local rc=$?
    printf '%s\n' "$rc" >"$stage/build.exit.next"
    mv -f -- "$stage/build.exit.next" "$stage/build.exit"
    mark "$work_phase exit=$rc"
}
trap finish EXIT
[[ "$stage" == "$root/log/v41-eager-candidate."* ]]
[[ $(git -C "$source_dir" rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
pkg=$(realpath -- "$(cat "$root/source-input/package-ready.txt")")
[[ "$pkg" == "$source_dir/build/lib.linux-aarch64-"* && -x "$pkg/xllm/xllm" ]]
b="$source_dir/build/cmake.linux-aarch64-cpython-312"
test -s "$b/build.ninja"
base_engine=$(sha256sum "$pkg/xllm/xllm" | cut -d ' ' -f 1)
candidate_pkg="$candidate/${pkg#"$source_dir"/}"
if [[ "$mode" == start ]]; then
    mark copy
    work_phase=copy
    cp -a --reflink=auto -- "$source_dir" "$candidate"
    [[ $(git -C "$candidate" rev-parse --show-toplevel) == "$candidate" ]]
    test -x "$candidate/${pkg#"$source_dir"/}/xllm/xllm"
    patches=(
        xllm-v41-mixed-projections.patch
        xllm-v41-dspark-draft-construction.patch
        xllm-v41-draft-grouped-cache-layout.patch
        xllm-v41-draft-attention-backend.patch
        xllm-v41-draft-hidden-state.patch
        xllm-v41-draft-verify-request-blocks.patch
        draft-eager-trial-admission.patch
        xllm-v41-csa2-query-tile.patch
        xllm-v41-engram-mmap-lock.patch
        xllm-optional-tilelang-init.patch
    )
    work_phase=patch
    mark patch
    : >"$stage/applied-patches.sha256"
    for name in "${patches[@]}"; do
        path="$stage/patches/$name"
        git -C "$candidate" apply --check --whitespace=error "$path"
        git -C "$candidate" apply "$path"
        (cd "$stage/patches"; sha256sum "$name") >>"$stage/applied-patches.sha256"
    done
    # Package Python files are copied by setuptools in a full build. An incremental
    # CMake relink needs the modified Python files explicitly synced.
    for rel in \
        xllm/python/__init__.py \
        xllm/python/model_platform_support.py \
        xllm/python/registry.py \
        xllm/python/models/deepseek_v41.py \
        xllm/python/models/deepseek_v41_dspark.py \
        xllm/python/models/deepseek_v41_engram_uva.py \
        xllm/python/model_executor/executor.py \
        xllm/python/attention/csa2_attention.py; do
        install -D -m 644 "$candidate/$rel" "$candidate_pkg/$rel"
    done
else
    [[ $(git -C "$candidate" rev-parse --show-toplevel) == "$candidate" ]]
    [[ $(wc -l <"$stage/applied-patches.sha256") == 10 ]]
    (cd "$stage/patches"; sha256sum -c --quiet "$stage/applied-patches.sha256")
fi
build_env=()
if [[ -s "$root/source-input/rust-cargo-home.txt" ]]; then
    cargo_home=$(cat "$root/source-input/rust-cargo-home.txt")
    [[ "$cargo_home" == "$source_dir/build/"* ]]
    build_env+=(-e "CARGO_HOME=$cargo_home" -e CARGO_NET_OFFLINE=true -e CARGO_BUILD_JOBS=4)
fi
if [[ -s "$root/source-input/mooncake-go-cache.txt" ]]; then
    go_cache=$(cat "$root/source-input/mooncake-go-cache.txt")
    [[ "$go_cache" == "$source_dir/build/"* ]]
    build_env+=(-e "GOPROXY=file://$go_cache/proxy" -e "GOMODCACHE=$go_cache/modules"
                 -e "GOCACHE=$go_cache/build-cache" -e GOTOOLCHAIN=local)
fi
work_phase=ninja
mark ninja
timeout --kill-after=20 3600 docker run --rm --runtime runc --network none --cpus 8 --memory 60g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 \
    "${build_env[@]}" \
    -v "$root:$root:ro" -v "$candidate:$source_dir" -v "$stage:/task18-candidate" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -w "$source_dir" \
    --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    site=$(python3 -c '"'"'import sysconfig; print(sysconfig.get_path("purelib"))'"'"')
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$site/torch/lib:$site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    torch_npu_headers="$site/torch_npu/include/torch_npu"
    test -s "$torch_npu_headers/csrc/libs/torch_npu.h"
    if [[ ! -e "$torch_npu_headers/torch_npu.h" ]]; then
        ln -s csrc/libs/torch_npu.h "$torch_npu_headers/torch_npu.h"
    fi
    ninja -C "$1" -n xllm > /task18-candidate/ninja-preview.log
    ninja -C "$1" -j 8 xllm
    export PYTHONPATH="$2${PYTHONPATH:+:$PYTHONPATH}"
    python3 -c '"'"'from xllm.python import registry; assert "deepseek_v41_dspark" in registry._REGISTRY'"'"'
    set +e
    "$2/xllm/xllm" --help > /task18-candidate/xllm-help.txt 2>&1
    help_status=$?
    set -e
    if ((help_status != 0 && help_status != 1)); then exit "$help_status"; fi
    grep -q -- "disable_graph_warmup" /task18-candidate/xllm-help.txt
  ' candidate "$b" "$pkg"
work_phase=verify
mark verify
[[ $(sha256sum "$pkg/xllm/xllm" | cut -d ' ' -f 1) == "$base_engine" ]]
compiled=$(sha256sum "$candidate_pkg/xllm/xllm" | cut -d ' ' -f 1)
[[ "$compiled" != "$base_engine" ]]
printf '%s\n' "$compiled" >"$stage/engine.sha256"
printf '%s\n' "$candidate_pkg" >"$stage/package-ready.txt"
