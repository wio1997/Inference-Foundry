#!/usr/bin/env bash
set -euo pipefail
umask 077

parent=$(realpath -- "$1")
fair=$(realpath -- "$2")
stage=$(realpath -- "$3")
[[ "$(cat "$parent/engine-build.exit")" == 0 && "$(cat "$fair/build.exit")" == 0 ]]
cd -- "$stage"
exec {guard}>build.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >build.exit.next
    mv -- build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet inputs.sha256

mkdir patched tmp
for spec in \
    'ac4392f0378b64ab105f0785f193bfd6868f7eebc212fad6280d48544791abad xllm/core/scheduler/scheduler_policy.cpp' \
    '6f6ca935f8cfbbaee6112bc0bfda5d8ec957d94b1979c80ae39831d714514195 xllm/core/framework/speculative/draft_extend_input.cpp' \
    '3858501c2838708a4722f2556e9934787246422d662c6ae1289aae9d89939dba xllm/core/framework/speculative/draft_extend_input.h' \
    '670d2b4b4360130b89d99159ae2177d656d7e2383b9175b437fd6c59aa655fa1 xllm/core/runtime/llm_worker_impl.cpp'; do
    read -r sha path <<<"$spec"
    printf '%s  %s\n' "$sha" "$parent/source/$path" | sha256sum --check --strict --quiet
    install -D -m 644 "$parent/source/$path" "patched/$path"
done
(
    cd patched
    git apply --check ../scheduler_policy.patch ../dspark-fallback-context.patch
    git apply ../scheduler_policy.patch ../dspark-fallback-context.patch
)
cp -- patched/xllm/core/{scheduler/scheduler_policy.cpp,framework/speculative/draft_extend_input.cpp,runtime/llm_worker_impl.cpp} .
if (( $# > 3 )); then
    probe_source=$(realpath -- "$4")
    for source_name in draft_extend_input.cpp llm_worker_impl.cpp probe_dpspark_context.cpp; do
        cmp "$source_name" "$probe_source/$source_name"
    done
    cmp patched/xllm/core/framework/speculative/draft_extend_input.h \
        "$probe_source/patched/xllm/core/framework/speculative/draft_extend_input.h"
    cp -- "$probe_source"/{probe-receipt.json,probe_context.log,draft_extend_input.cpp.o,llm_worker_impl.cpp.o} .
fi

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
header=xllm/core/framework/speculative/draft_extend_input.h
timeout --kill-after=20 1500 docker run --rm --runtime runc --network none --cpus 4 --memory 48g \
    --cap-drop ALL --security-opt no-new-privileges --security-opt seccomp=unconfined \
    --label task=TASK-18 --label "task18.run=${stage##*/}" \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e ASCEND_VISIBLE_DEVICES=void \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e CCACHE_DISABLE=1 -e TMPDIR=/candidate/tmp \
    -v "$parent:/task18-engine:ro" -v "$stage:/candidate" -v "$fair:/candidate/fair-input:ro" \
    -v "$stage/patched/$header:/task18-engine/source/$header:ro" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -w /task18-engine/source --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        test -z "$(find /dev -maxdepth 1 -name "davinci[0-9]*" -print -quit)"
        python_site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        npu_headers="$python_site/torch_npu/include/torch_npu"
        test -r "$npu_headers/csrc/libs/torch_npu.h"
        if [[ ! -e "$npu_headers/torch_npu.h" ]]; then
            ln -s csrc/libs/torch_npu.h "$npu_headers/torch_npu.h"
        fi
        build=/task18-engine/source/build/cmake.linux-aarch64-cpython-312
        package=/task18-engine/source/build/lib.linux-aarch64-cpython-312/xllm
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$python_site/torch/lib:$python_site/torch_npu/lib:$package:$package/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        if [[ ! -s /candidate/probe-receipt.json ]]; then
            python3 -B /candidate/run_dpspark_context_probe.py "$build" "$package/xllm" /candidate
        fi
        python3 -B /candidate/relink_pr3011_dp_budget_with_dspark.py /task18-engine/source /candidate > /candidate/engine-build.json
        ldd /candidate/xllm > /candidate/ldd.txt
        if grep -Fq "not found" /candidate/ldd.txt; then exit 1; fi
    ' >build.log 2>&1
