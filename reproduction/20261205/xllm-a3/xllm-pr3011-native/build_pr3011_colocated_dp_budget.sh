#!/usr/bin/env bash
set -euo pipefail
umask 077

parent=$(realpath -- "$1")
stage=$(realpath -- "$2")
[[ $(cat "$parent/engine-build.exit") == 0 && $(git -C "$parent/source" rev-parse HEAD) == 583d5e69182c2958107360246f6301bc94045c0d ]]
cd "$stage"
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
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
mkdir -p tmp
timeout --kill-after=20 1200 docker run --rm --runtime runc --network none --cpus 4 --memory 48g \
    --cap-drop ALL --security-opt no-new-privileges --security-opt seccomp=unconfined \
    --label task=TASK-18 --label "task18.run=${stage##*/}" \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e ASCEND_VISIBLE_DEVICES=void \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e CCACHE_DISABLE=1 -e TMPDIR=/candidate/tmp \
    -v "$parent:/task18-engine:ro" -v "$stage:/candidate" \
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
        package=/task18-engine/source/build/lib.linux-aarch64-cpython-312/xllm
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$python_site/torch/lib:$python_site/torch_npu/lib:$package:$package/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        python3 -B /candidate/relink_pr3011_colocated_dp_budget.py /task18-engine/source /candidate > /candidate/engine-build.json
        ldd /candidate/xllm > /candidate/ldd.txt
        if grep -Fq "not found" /candidate/ldd.txt; then exit 1; fi
        result=0
        /candidate/xllm --helpfull >/candidate/xllm-help.txt 2>&1 || result=$?
        [[ "$result" == 0 || "$result" == 1 ]]
        grep -Fq num_speculative_tokens /candidate/xllm-help.txt
    ' >build.log 2>&1
