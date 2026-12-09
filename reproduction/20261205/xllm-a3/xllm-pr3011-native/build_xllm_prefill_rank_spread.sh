#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
stage="$job/stage"
cd -- "$job"
exec {guard}>build.lock
flock -n "$guard"
finish() {
    local rc=$?
    printf '%s\n' "$rc" >build.exit.next
    mv -f -- build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'validating-pinned-build-input\n' >build.phase
[[ -d "$job/input/source" && -s "$job/input/libscheduler.a" && -s "$job/input/xllm" ]]
printf '%s  %s\n' ecf2f4d701c622c716578456585426e2a7eefd5751b56852552e6b850a88b706 \
    "$job/input/caches/vcpkg_installed/arm64-linux/include/folly/MPMCQueue.h" |
    sha256sum --strict --check
(cd -- "$stage" && sha256sum --check --strict --quiet inputs.sha256)
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
mkdir -- "$stage/tmp"
printf 'compiling-one-arm64-scheduler-object\n' >build.phase
timeout --kill-after=20 1200 docker run --rm --runtime runc --network none --cpus 2 --cpu-shares 128 --memory 48g \
    --cap-drop ALL --security-opt no-new-privileges --security-opt seccomp=unconfined \
    --label task=TASK-18 --label "task18.run=${job##*/}" \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e ASCEND_VISIBLE_DEVICES=void \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e CCACHE_DISABLE=1 -e TMPDIR=/candidate/tmp \
    -v "$job/input:/task18-engine:ro" -v "$stage:/candidate" \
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
        python3 -B /candidate/relink_cold32_prefill_probe.py /task18-engine /candidate > /candidate/engine-build.json
        ldd /candidate/xllm > /candidate/ldd.txt
        if grep -Fq "not found" /candidate/ldd.txt; then exit 1; fi
        result=0
        /candidate/xllm --helpfull >/candidate/xllm-help.txt 2>&1 || result=$?
        [[ "$result" == 0 || "$result" == 1 ]]
        grep -Fq num_speculative_tokens /candidate/xllm-help.txt
    ' >build.log 2>&1
printf 'arm64-link-and-cli-verified\n' >build.phase
