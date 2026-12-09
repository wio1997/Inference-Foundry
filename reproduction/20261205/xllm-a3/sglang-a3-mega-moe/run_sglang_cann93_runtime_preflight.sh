#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
cd -- "$stage"
exec {guard}>preflight.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >preflight.exit.next
    mv -f -- preflight.exit.next preflight.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
sglang=${TASK18_SGLANG_BASE:-quay.io/ascend/sglang:cann9.2.0-a3-20261111}
cann=${TASK18_CANN_BASE:-task18-xllm-a3-current:44f3ca5ed6fd}
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$sglang") == \
   'sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 arm64' ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$cann") == \
   'sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c arm64' ]]
candidate="task18-sglang-cann93-runtime:${stage##*.}"

printf 'building-isolated-sglang-cann93-runtime\n' >preflight.phase
timeout --kill-after=30 1800 docker build --pull=false --network=none \
    --build-arg "SGLANG_BASE=$sglang" --build-arg "CANN_BASE=$cann" \
    --file Dockerfile.cann93-runtime-check --tag "$candidate" . >build.log 2>&1
docker image inspect --format '{{.Id}} {{.Architecture}}' "$candidate" >candidate-image.txt

printf 'checking-torch-and-cann93-provider-on-cpu\n' >preflight.phase
timeout --kill-after=20 360 docker run -i --rm --runtime runc --network none \
    --cpus 4 --memory 24g --label task=TASK-18 --cap-drop ALL \
    --security-opt no-new-privileges --security-opt seccomp=unconfined \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    --tmpfs /usr/local/Ascend/cann-9.2.0:ro \
    -v "$stage:/task" -w /task -e ASCEND_VISIBLE_DEVICES=void \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 \
    -e MAX_JOBS=2 -e TORCH_EXTENSIONS_DIR=/task/extension-cache \
    --entrypoint /bin/bash "$candidate" -s >runtime-check.log 2>&1 <<'SH'
set -e
remove_old_toolkit() {
    local entry
    local -a kept=() entries=()
    IFS=: read -r -a entries <<< "$1"
    for entry in "${entries[@]}"; do
        if [[ -n "$entry" && "$entry" != *'/cann-9.2.0'* ]]; then
            kept+=("$entry")
        fi
    done
    (IFS=:; printf '%s' "${kept[*]}")
}
export PATH=$(remove_old_toolkit "$PATH")
export PYTHONPATH=$(remove_old_toolkit "${PYTHONPATH:-}")
export LD_LIBRARY_PATH=$(remove_old_toolkit "${LD_LIBRARY_PATH:-}")
unset ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_OPP_PATH ASCEND_AICPU_PATH
source /usr/local/Ascend/cann-9.3.0.P256/set_env.sh
test -z "$(find /dev -maxdepth 1 -name 'davinci[0-9]*' -print -quit)"
python3 -B - <<'PY'
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from inspect import signature
import json
from pathlib import Path

import torch
import torch_npu

module = import_module("cann_ops_transformer.ops.mc2.mega_moe.mega_moe")
source = Path(module.__file__).resolve()
assert sha256(source.read_bytes()).hexdigest() == "13820e696876bc955c1bc09932264b06eae6fbb29c953347143040599fb05473"
assert "shared_expert_quant_out_dtype" in signature(module.mega_moe).parameters
maps = Path("/proc/self/maps").read_text()
old_libraries = sorted({Path(line.split()[-1]).name for line in maps.splitlines()
                        if "/cann-9.2.0/" in line})
assert not old_libraries, f"Unexpected old toolkit libraries: {old_libraries}"
assert torch.__version__ == "2.13.0+cpu"
assert version("torch_npu") == "2.13.0"
record = {
    "torch": torch.__version__,
    "torch_npu": version("torch_npu"),
    "sglang": version("sglang"),
    "sgl_kernel_npu": version("sgl-kernel-npu"),
    "provider_sha256": sha256(source.read_bytes()).hexdigest(),
    "explicit_shared_int8_parameter_available": True,
    "old_toolkit_shared_libraries_mapped": False,
    "device_scope": "CPU-only import and interface check",
}
Path("/task/runtime-check.json").write_text(json.dumps(record, indent=2) + "\n")
PY
SH
test -s runtime-check.json
printf 'cann93-torch213-provider-import-verified\n' >preflight.phase
