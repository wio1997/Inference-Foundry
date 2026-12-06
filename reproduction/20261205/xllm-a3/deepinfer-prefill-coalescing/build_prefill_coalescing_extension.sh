#!/usr/bin/env bash
set -euo pipefail
umask 077

original=$(realpath -- "$1")
stage=$(realpath -- "$2")
cd -- "$stage"
finish() {
    local status=$?
    printf '%s\n' "$status" >build.exit.next
    mv -f -- build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet SHA256SUMS
printf '%s  %s\n' \
    9c156c8cb92045bec85ec6c1fc7f1deb3a23241f0c7699e04be8212aff1f07ed "$original/csrc/engine/scheduler.hpp" \
    df67b1e66c1f528e69885e3d4bcb6e2ce130261981dd26017b04ea57eee2daec "$original/deepinfer/config.py" \
    1f6714b97832db491a72c69353251b938fc36cf330567b72301b8e935336d45f "$original/deepinfer/environ.py" \
    | sha256sum --check --quiet
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Architecture}}' "$image") == arm64 ]]
source="$stage/source"
mkdir "$source"
cp -a --reflink=auto -- "$original/." "$source/"
install -m 600 scheduler.hpp prefill_coalesce.hpp "$source/csrc/engine/"
install -m 600 config.py environ.py "$source/deepinfer/"

timeout --kill-after=30 1800 docker run -i --rm --runtime runc --network none --security-opt seccomp=unconfined \
    --cpus 3 --memory 24g --ulimit core=0:0 --label task=TASK-18 --entrypoint /bin/bash \
    -e DEEPINFER_ACCELERATOR=ascend -e DEEPINFER_ASCEND_DEVICE=910c -e DEEPINFER_USE_NEXTN_DECODE=0 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MAX_JOBS=2 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/task/source -e GLOO_SOCKET_IFNAME=lo \
    -v "$stage:/candidate" -v "$source:/task/source" -w /task/source "$image" -s <<'BUILD'
set -euo pipefail
source /usr/local/Ascend/cann-9.2.1/set_env.sh
test "$(uname -m)" = aarch64
torch_npu_lib=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch_npu").origin).parent / "lib")')
test -r "$torch_npu_lib/libtorch_npu.so"
export LD_LIBRARY_PATH="$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
temp=/task/source/build/ascend-910c-cann9.2-aarch64/temp.linux-aarch64-cpython-312
grep -Fq 'build /task/source/' "$temp/build.ninja"
python3 setup.py build_ext --build-temp "$temp" --build-lib /candidate/native-build
extensions=(/candidate/native-build/deepinfer/_C.cpython-312-aarch64-linux-gnu.so)
test -s "${extensions[0]}"
file="${extensions[0]##*/}"
install -D -m 755 "${extensions[0]}" "/task/source/deepinfer/_so/ascend-910c-cann9.2-aarch64/$file"
sha256sum "${extensions[0]}" | cut -d ' ' -f 1 >/candidate/extension.sha256
timeout 150 python3 /candidate/probe_native_prefill_votes.py
BUILD
test -s native-scheduler-probe.json
