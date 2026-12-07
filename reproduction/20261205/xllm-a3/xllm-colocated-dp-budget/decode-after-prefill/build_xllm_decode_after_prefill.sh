#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
acl=$(realpath -- "$3")
previous=$(realpath -- "$4")
cd "$stage"
exec {guard}>build.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >build.exit.next; mv -- build.exit.next build.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet inputs.sha256

alias="$root/source-input/source"
build="$alias/build/cmake.linux-aarch64-cpython-312"
package="$alias/build/lib.linux-aarch64-cpython-312/xllm"
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
timeout --kill-after=20 1200 docker run --rm --runtime runc --network none --cpus 4 --memory 48g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 --label task18.run=xllm-decode-after-prefill-build \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e OMP_NUM_THREADS=1 -e CCACHE_DISABLE=1 \
    -v "$root:$root:ro" -v "$acl/source:$alias:ro" -v "$previous:/previous:ro" -v "$stage:/candidate" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -w "$alias" \
    --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        npu_headers="$site/torch_npu/include/torch_npu"
        test -s "$npu_headers/csrc/libs/torch_npu.h"
        if [[ ! -e "$npu_headers/torch_npu.h" ]]; then ln -s csrc/libs/torch_npu.h "$npu_headers/torch_npu.h"; fi
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$site/torch/lib:$site/torch_npu/lib:$2:$2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        python3 -B /candidate/link_xllm_decode_after_prefill.py "$1" "$2/xllm" \
            "$3/xllm/core/scheduler/prefill_first_policy.cpp" /previous /candidate >/candidate/engine-build.json
        rc=0
        /candidate/xllm --help >/candidate/xllm-help.txt 2>&1 || rc=$?
        ((rc == 0 || rc == 1))
        grep -q disable_graph_warmup /candidate/xllm-help.txt
    ' xllm-decode-after-prefill "$build" "$package" "$alias" >build.log 2>&1
