#!/usr/bin/env bash
set -euo pipefail
umask 077

previous=$(realpath -e -- "$1")
stage=$(realpath -e -- "$2")
cd -- "$stage"
exec {guard}>build.lock
flock -n "$guard"
[[ ! -e build.exit && $(cat "$previous/build.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >build.exit.next
    mv -f -- build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict inputs.sha256
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source="$stage/source"
mkdir -- "$source"
cp -a --reflink=auto -- "$previous/source/." "$source/"
(
    cd -- "$source"
    sha256sum --check --strict "$stage/slot-vote-source.sha256"
    git apply --check "$stage/prefill-burst-yield.patch"
    git apply "$stage/prefill-burst-yield.patch"
    sha256sum --check --strict "$stage/burst-yield-source.sha256"
)
printf 'building-native-extension-on-cpu\n' >build.phase
timeout --kill-after=30 1800 docker run -i --rm --runtime runc --network none \
    --security-opt seccomp=unconfined --cpus 3 --memory 24g --ulimit core=0:0 \
    --label task=TASK-18 --entrypoint /bin/bash \
    -e DEEPINFER_ACCELERATOR=ascend -e DEEPINFER_ASCEND_DEVICE=910c -e DEEPINFER_USE_NEXTN_DECODE=0 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MAX_JOBS=2 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/task/source \
    -v "$stage:/candidate" -v "$source:/task/source" -w /task/source "$image" -s <<'BUILD'
set -euo pipefail
source /usr/local/Ascend/cann-9.2.1/set_env.sh
torch_npu_lib=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch_npu").origin).parent / "lib")')
test -r "$torch_npu_lib/libtorch_npu.so"
export LD_LIBRARY_PATH="$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
temp=/task/source/build/ascend-910c-cann9.2-aarch64/temp.linux-aarch64-cpython-312
grep -Fq 'build /task/source/' "$temp/build.ninja"
python3 setup.py build_ext --build-temp "$temp" --build-lib /candidate/native-build
extension=/candidate/native-build/deepinfer/_C.cpython-312-aarch64-linux-gnu.so
test -s "$extension"
sha256sum "$extension" | cut -d ' ' -f 1 >/candidate/extension.sha256
python3 -B /candidate/probe_burst_yield_state.py /task/source/csrc/engine/scheduler.hpp --work-dir /candidate \
    >/candidate/burst-yield-arm64-cpu-fixture.json
BUILD
test -s burst-yield-arm64-cpu-fixture.json
printf 'native-extension-built-and-cpu-fixture-complete\n' >build.phase
