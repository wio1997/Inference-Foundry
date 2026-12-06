#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
baseline=$(realpath -- "$2")
stage=$(realpath -- "$3")
cd -- "$stage"
source_alias="$root/source-input/source"
candidate_source="$baseline/source"
package=$(cat "$baseline/package-ready.txt")
[[ "$package" == "$candidate_source/build/lib.linux-aarch64-"* ]]
[[ "$stage" == "$root/log/xllm-colocated-dp-budget."* ]]
[[ $(git -C "$candidate_source" rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
printf '%s  %s\n' "$(cat "$baseline/engine.sha256")" "$package/xllm/xllm" | sha256sum --check --quiet
printf '%s  %s\n' c0c9956dc1a7ea218cd2de18fb9d947ad8dc41ecd32386270f6d8620781cfeb8 "$candidate_source/xllm/core/scheduler/continuous_scheduler.cpp" | sha256sum --check --quiet
sha256sum --check --quiet SHA256SUMS

finish() {
    local code=$?
    printf '%s\n' "$code" >build.exit.next
    mv -f -- build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM

build="$source_alias/build/cmake.linux-aarch64-cpython-312"
source_package="$source_alias${package#"$candidate_source"}"
target="$source_package/xllm/xllm"
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
timeout --kill-after=20 1200 docker run --rm --runtime runc --network none --cpus 4 --memory 48g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 \
    -e ASCEND_VISIBLE_DEVICES=void -e CCACHE_DISABLE=1 \
    -v "$root:$root:ro" -v "$candidate_source:$source_alias:ro" -v "$stage:/scheduler-output" \
    -v "$stage/continuous_scheduler.cpp:$source_alias/xllm/core/scheduler/continuous_scheduler.cpp:ro" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -w "$source_alias" \
    --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        site=$(python3 -c '"'"'import sysconfig; print(sysconfig.get_path("purelib"))'"'"')
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$site/torch/lib:$site/torch_npu/lib:$3/xllm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        headers="$site/torch_npu/include/torch_npu"
        test -s "$headers/csrc/libs/torch_npu.h"
        if [[ ! -e "$headers/torch_npu.h" ]]; then ln -s csrc/libs/torch_npu.h "$headers/torch_npu.h"; fi
        python3 /scheduler-output/build_xllm_scheduler_overlay.py "$1" "$2" /scheduler-output \
            >/scheduler-output/engine-build.json
        set +e
        /scheduler-output/xllm --help >/scheduler-output/xllm-help.txt 2>&1
        status=$?
        set -e
        if ((status != 0 && status != 1)); then exit "$status"; fi
        grep -q -- "disable_graph_warmup" /scheduler-output/xllm-help.txt
    ' xllm "$build" "$target" "$source_package"
grep -aqF XLLM_COLOCATED_DP_PREFILL_BUDGET xllm
[[ $(sha256sum xllm | cut -d ' ' -f 1) != "$(cat "$baseline/engine.sha256")" ]]
