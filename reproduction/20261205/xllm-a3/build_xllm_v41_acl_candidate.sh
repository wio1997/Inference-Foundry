#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$1"
root=$PWD
stage=$2
eager=$3
mode=${4:-start}
[[ "$mode" == start || "$mode" == resume ]]
candidate="$stage/source"
source_dir="$root/source-input/source"
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
finish() {
    local status=$?
    printf '%s\n' "$status" >"$stage/build.exit.next"
    mv -f -- "$stage/build.exit.next" "$stage/build.exit"
}
trap finish EXIT
[[ "$stage" == "$root/log/v41-acl-candidate."* && "$eager" == "$root/log/v41-eager-candidate."* ]]
[[ $(cat "$eager/build.exit") == 0 ]]
[[ $(git -C "$eager/source" rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
eager_pkg=$(cat "$eager/package-ready.txt")
[[ "$eager_pkg" == "$eager/source/build/lib.linux-aarch64-"* ]]
eager_sha=$(cat "$eager/engine.sha256")
[[ $(sha256sum "$eager_pkg/xllm/xllm" | cut -d ' ' -f 1) == "$eager_sha" ]]
if [[ "$mode" == start ]]; then
    echo copy
    cp -a --reflink=auto -- "$eager/source" "$candidate"
    [[ $(git -C "$candidate" rev-parse --show-toplevel) == "$candidate" ]]
    for f in draft-csa2-acl-request-layout.patch draft-csa2-acl-trial-admission.patch; do
        git -C "$candidate" apply --check --whitespace=error "$stage/$f"
        git -C "$candidate" apply "$stage/$f"
        (cd -- "$stage"; sha256sum "$f") >>"$stage/applied-patches.sha256"
    done
    pkg_relative=${eager_pkg#"$eager/source/"}
    candidate_pkg="$candidate/$pkg_relative"
    for f in xllm/python/attention/csa2_attention.py xllm/python/model_executor/executor.py \
             xllm/python/model_executor/runners/decode_acl_graph.py; do
        install -D -m 644 "$candidate/$f" "$candidate_pkg/$f"
    done
else
    [[ $(git -C "$candidate" rev-parse --show-toplevel) == "$candidate" ]]
    [[ $(wc -l <"$stage/applied-patches.sha256") == 2 ]]
    (cd -- "$stage"; sha256sum -c --quiet applied-patches.sha256)
    pkg_relative=${eager_pkg#"$eager/source/"}
    candidate_pkg="$candidate/$pkg_relative"
fi
build="$source_dir/build/cmake.linux-aarch64-cpython-312"
test -s "$candidate/${build#"$source_dir/"}/build.ninja"
echo ninja
timeout --kill-after=20 1200 docker run --rm --runtime runc --network none --cpus 4 --memory 48g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 \
    -v "$root:$root:ro" -v "$candidate:$source_dir" -v "$stage:/task18-candidate" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -w "$source_dir" \
    --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        site=$(python3 -c '"'"'import sysconfig; print(sysconfig.get_path("purelib"))'"'"')
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$site/torch/lib:$site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        headers="$site/torch_npu/include/torch_npu"
        test -s "$headers/csrc/libs/torch_npu.h"
        if [[ ! -e "$headers/torch_npu.h" ]]; then ln -s csrc/libs/torch_npu.h "$headers/torch_npu.h"; fi
        ninja -C "$1" -n xllm > /task18-candidate/ninja-preview.log
        ninja -C "$1" -j 4 xllm
        export PYTHONPATH="$2${PYTHONPATH:+:$PYTHONPATH}"
        python3 -c '"'"'import sys; from types import ModuleType; import xllm.python as runtime; kernels = ModuleType("xllm.python.kernels"); runtime.kernels = kernels; sys.modules[kernels.__name__] = kernels; from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphRunner; assert hasattr(DecodeAclGraphRunner,"_prepare_dsa_request_decode")'"'"'
        set +e
        "$2/xllm/xllm" --help > /task18-candidate/xllm-help.txt 2>&1
        help_status=$?
        set -e
        if ((help_status != 0 && help_status != 1)); then exit "$help_status"; fi
        grep -q -- "disable_graph_warmup" /task18-candidate/xllm-help.txt
    ' candidate "$build" "$source_dir/$pkg_relative"
[[ $(sha256sum "$eager_pkg/xllm/xllm" | cut -d ' ' -f 1) == "$eager_sha" ]]
compiled=$(sha256sum "$candidate_pkg/xllm/xllm" | cut -d ' ' -f 1)
[[ "$compiled" != "$eager_sha" ]]
printf '%s\n' "$compiled" >"$stage/engine.sha256"
printf '%s\n' "$candidate_pkg" >"$stage/package-ready.txt"
