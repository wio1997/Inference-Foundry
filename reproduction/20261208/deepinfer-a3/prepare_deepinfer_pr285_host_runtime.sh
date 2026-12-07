#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
work="$root/deepinfer-pr285"
source="$work/source"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
flashmla=$(cat "$work/flashmla-runtime-ready.txt")
[[ "$flashmla" == "$work/flashmla-runtime."* && -f "$flashmla/flash_mla/flash_mla_interface.py" ]]
mapfile -t extensions < <(find "$source/build/ascend-910c-cann9.2-aarch64" -type f -name '_C.cpython-312-aarch64-linux-gnu.so' -print)
[[ ${#extensions[@]} == 1 ]]
printf '%s  %s\n' cfab642244e1482251818976884f449c53a043abe23cafc91ad496896d7571e4 "${extensions[0]}" | sha256sum -c

staging=$(mktemp -d "$work/host-runtime.XXXXXX")
mkdir "$staging/source"
for directory in deepinfer deep_cluster examples deploy; do
  cp -al -- "$source/$directory" "$staging/source/$directory"
done
native="$staging/source/deepinfer/_so/ascend-910c-cann9.2-aarch64"
install -D -m 0755 -- "${extensions[0]}" "$native/${extensions[0]##*/}"
docker run -i --rm --runtime runc --network none --cpus 1 --memory 2g --label task=TASK-18 \
  --security-opt seccomp=unconfined -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e DEEPINFER_ASCEND_DEVICE=910c -e DEEPINFER_ACCELERATOR=ascend \
  -e PYTHONPATH=/deepinfer-source:/flashmla -v "$staging/source:/deepinfer-source:ro" \
  -v "$flashmla:/flashmla:ro" --entrypoint /bin/bash "$image" -s > "$staging/cpu-import.json" <<'CHECK'
set -e
source /usr/local/Ascend/cann-9.2.1/set_env.sh
torch_npu_lib=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch_npu").origin).parent / "lib")')
test -r "$torch_npu_lib/libtorch_npu.so"
export LD_LIBRARY_PATH="$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 - <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import torch
from deepinfer import _C
from flash_mla.flash_mla_interface import FlashMLASchedMeta

extension = Path(_C.__file__).resolve()
assert extension.is_relative_to('/deepinfer-source/deepinfer/_so/ascend-910c-cann9.2-aarch64')
assert hasattr(_C, 'engine') and hasattr(_C, 'cuda_utils')
flash_interface = Path(sys.modules[FlashMLASchedMeta.__module__].__file__).resolve()
assert flash_interface.is_relative_to('/flashmla')
assert not {'flash_mla.npu', 'flash_mla.cuda'} & sys.modules.keys()
print(json.dumps({
    'python': sys.version.split()[0], 'torch': torch.__version__,
    'deepinfer_extension_sha256': hashlib.sha256(extension.read_bytes()).hexdigest(),
    'flashmla_interface_sha256': hashlib.sha256(flash_interface.read_bytes()).hexdigest(),
    'scope': 'CPU imports in the fixed CANN 9.2.1 ARM64 image',
}, indent=2))
PY
CHECK
printf '%s\n' "$staging" > "$work/host-runtime-ready.txt.next"
mv -f -- "$work/host-runtime-ready.txt.next" "$work/host-runtime-ready.txt"
