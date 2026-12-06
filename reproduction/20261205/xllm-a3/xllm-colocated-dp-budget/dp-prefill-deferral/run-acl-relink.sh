#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "$1")
stage=$(realpath "$2")
acl=$(realpath "$3")
probe=$(realpath "$4")
previous=$(realpath "$5")
baseline_sha=$(cat "$acl/engine.sha256")
alias_path="$root/source-input/source"
build="$alias_path/build/cmake.linux-aarch64-cpython-312"
package=$(cat "$acl/package-ready.txt")
test "$package" = "$acl/source/build/lib.linux-aarch64-cpython-312"
target="$alias_path${package#"$acl/source"}/xllm/xllm"
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
finish() {
    local rc=$?
    printf '%s\n' "$rc" >"$stage/build.exit.next"
    mv -f "$stage/build.exit.next" "$stage/build.exit"
}
trap finish EXIT
test "$(cat "$probe/probe.exit")" = 0
test "$(cat "$previous/build.exit")" = 0
test "$baseline_sha" = 78c607eae8a2fbba5ca1cbe3e933896840e42077cce4dca1af73ca54e9a9ae3c
timeout --kill-after=15 900 docker run --rm --runtime runc --network none --cpus 4 --memory 48g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e ASCEND_VISIBLE_DEVICES=void \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e CCACHE_DISABLE=1 \
    -e PYTHONPATH=/probe -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$root:$root:ro" -v "$acl/source:$alias_path:ro" \
    -v "$probe:/probe:ro" -v "$previous:/previous:ro" -v "$stage:/candidate" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -w "$alias_path" --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        headers="$site/torch_npu/include/torch_npu"
        test -s "$headers/csrc/libs/torch_npu.h"
        if [[ ! -e "$headers/torch_npu.h" ]]; then ln -s csrc/libs/torch_npu.h "$headers/torch_npu.h"; fi
        package=$(dirname "$2")
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$site/torch/lib:$site/torch_npu/lib:$package:$package/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        python3 /candidate/relink_acl_scheduler_candidate.py "$1" "$2" "$3" /probe /previous "$4" /candidate >/candidate/engine-build.json
        rc=0
        /candidate/xllm --help >/candidate/xllm-help.txt 2>&1 || rc=$?
        ((rc == 0 || rc == 1))
        grep -q disable_graph_warmup /candidate/xllm-help.txt
    ' acl-candidate "$build" "$target" "$alias_path/xllm/core/scheduler/scheduler_policy.cpp" "$baseline_sha"
