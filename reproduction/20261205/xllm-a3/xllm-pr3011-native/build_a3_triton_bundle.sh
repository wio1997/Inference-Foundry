#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Private compiler stage required}")
checkout=$(realpath -- "${2:?Verified PR source required}")
pool=$(realpath -- "${3:?Shared device lock directory required}")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "${4:?Legacy device lock directory required}")
physical=${5:?Physical device required}
[[ "$physical" =~ ^[0-7]$ ]]
revision=583d5e69182c2958107360246f6301bc94045c0d
tree=874c35959cdcfbf8c838a9739dd833414cf5948b
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
cd "$stage"
source ./acquire_910c_node.sh
exec {compiler_fd}>triton-build.lock
flock -n "$compiler_fd"
[[ ! -e binary && ! -e binary.sha256 && ! -e compile.exit ]]
finish() { local status=$?; printf '%s\n' "$status" >compile.exit.next; mv -- compile.exit.next compile.exit; }
trap finish EXIT
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
acquire_910c_node "$pool" "$stage/npu-before.txt" 900 physical-device "$physical"
logical=$((2 * physical))
name="task18-xllm-pr3011-triton-${stage##*.}"
npu_smi=$(command -v npu-smi)
mkdir -p cache ascend

timeout --kill-after=20 900 docker run --rm --name "$name" --runtime ascend --network none \
    --cpus 8 --memory 32g --security-opt seccomp=unconfined --label task=TASK-18 \
    --label "task18.run=$name" -e "ASCEND_VISIBLE_DEVICES=$logical" \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e TRITON_ASCEND_ARCH=Ascend910_9382 \
    -e "XLLM_TRITON_SOURCE_REVISION=$revision" -e "XLLM_TRITON_SOURCE_TREE=$tree" \
    -e TRITON_CACHE_DIR=/stage/cache -e ASCEND_PROCESS_LOG_PATH=/stage/ascend \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e PYTHONDONTWRITEBYTECODE=1 -v "$checkout:/xllm-source:ro" -v "$stage:/stage" \
    -v "$npu_smi:/usr/local/bin/npu-smi:ro" \
    -w /xllm-source --entrypoint /bin/bash "$image" -lc '
        set -eo pipefail
        test "$(git rev-parse HEAD)" = "$XLLM_TRITON_SOURCE_REVISION"
        test "$(git rev-parse "HEAD^{tree}")" = "$XLLM_TRITON_SOURCE_TREE"
        test -z "$(git status --porcelain --untracked-files=no)"
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        python_site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        export LD_LIBRARY_PATH="$python_site/torch/lib:$python_site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export PYTHONPATH="/xllm-source${PYTHONPATH:+:$PYTHONPATH}"
        python3 -B -c "import torch, torch_npu; assert torch.npu.device_count() == 1; assert torch.npu.get_device_name(0) == \"Ascend910_9382\""
        python3 -B scripts/build_support/npu_triton.py \
            --source-dir xllm-kernel/csrc/npu/triton_adapter/kernels --binary-dir /stage/binary
    ' >compiler.log 2>&1

python3 -B - binary <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
binaries = set(root.glob("*.npubin"))
if not binaries or len(root.joinpath(".cache_fingerprint").read_text().strip()) != 64:
    raise ValueError("Expected an upstream-native bundle and its build fingerprint")
for binary in binaries:
    metadata = json.loads(binary.with_suffix(".json").read_bytes())
    target = metadata.get("target")
    if isinstance(target, dict):
        arch = target["arch"]
    else:
        arch = metadata["arch"]
    if arch != "Ascend910_9382" or metadata["kernel_name"] != binary.stem:
        raise ValueError(f"Unexpected metadata for {binary.name}")
print(f"Verified {len(binaries)} Ascend910_9382 binaries")
PY
find binary -type f -print0 | sort -z | xargs -0 sha256sum >binary.sha256.next
mv binary.sha256.next binary.sha256
