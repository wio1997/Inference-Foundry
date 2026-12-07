#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
acl=$(realpath -- "$2")
scheduler=$(realpath -- "$3")
stage=$(realpath -- "$4")
cd "$stage"
exec {guard}>build.lock
flock -n "$guard"
finish() { local rc=$?; printf '%s\n' "$rc" >build.exit.next; mv -f build.exit.next build.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet stage.sha256
(cd source && sha256sum --check --quiet "$stage/candidate.sha256")
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
alias_path="$root/source-input/source"
build="$alias_path/build/cmake.linux-aarch64-cpython-312"
target="$alias_path/build/lib.linux-aarch64-cpython-312/xllm/xllm"
expected=9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc
timeout --kill-after=20 1500 docker run --rm --runtime runc --network none --cpus 4 --memory 32g \
  --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
  -e ASCEND_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e CCACHE_DISABLE=1 \
  -v "$root:$root:ro" -v "$acl/source:$alias_path:ro" -v "$stage:/candidate" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -w "$alias_path" --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
    headers="$site/torch_npu/include/torch_npu"
    test -s "$headers/csrc/libs/torch_npu.h"
    if [[ ! -e "$headers/torch_npu.h" ]]; then ln -s csrc/libs/torch_npu.h "$headers/torch_npu.h"; fi
    package=$(dirname "$3")
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$site/torch/lib:$site/torch_npu/lib:$package:$package/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    python3 -B /candidate/compile_grouped_qli.py "$1" "$2" /candidate >/candidate/compile.jsonl
    printf "0\n" >/candidate/compile.exit
    python3 -B /candidate/link_grouped_qli.py "$2" "$3" "$4" /candidate "$5" >/candidate/link.json
    result=0
    /candidate/linked/xllm --help >/candidate/linked/help.txt 2>&1 || result=$?
    ((result == 0 || result == 1))
    grep -q disable_graph_warmup /candidate/linked/help.txt
    python3 -B /candidate/probe_grouped_qli.py /candidate/source/xllm/python/attention/csa2_attention.py >/candidate/cpu-qli.jsonl
  ' xllm-grouped-qli "$alias_path" "$build" "$target" "$scheduler" "$expected" >build.log 2>&1
