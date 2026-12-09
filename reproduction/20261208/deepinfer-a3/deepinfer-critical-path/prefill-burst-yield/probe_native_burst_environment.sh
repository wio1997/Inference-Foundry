#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
source="$stage/source"
delivery="$stage/delivery"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
extension=6120bf6efb775b0f75f5ce3fcce6816ca7772ca8b95957e6b978059fb228ca84
[[ $(cat "$stage/build.exit") == 0 ]]
printf '%s\n' "$extension  $delivery/_C.cpython-312-aarch64-linux-gnu.so" | sha256sum --check --strict --quiet
timeout --kill-after=15 300 docker run -i --rm --runtime runc --network none --cpus 2 --memory 8g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 --entrypoint /bin/bash \
    -e DEEPINFER_ACCELERATOR=ascend -e DEEPINFER_ASCEND_DEVICE=910c -e DEEPINFER_USE_NEXTN_DECODE=0 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/task/source -e "TASK18_EXPECTED_EXTENSION=$extension" \
    -v "$source:/task/source:ro" \
    -v "$delivery/_C.cpython-312-aarch64-linux-gnu.so:/task/source/deepinfer/_so/ascend-910c-cann9.2-aarch64/_C.cpython-312-aarch64-linux-gnu.so:ro" \
    -w /task/source "$image" -s <<'PROBE'
set -euo pipefail
source /usr/local/Ascend/cann-9.2.1/set_env.sh
torch_npu_lib=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch_npu").origin).parent / "lib")')
export LD_LIBRARY_PATH="$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset DEEPINFER_MAX_CONSECUTIVE_PREFILL_STEPS
for expected in 0 16; do
    if [[ "$expected" == 16 ]]; then
        export DEEPINFER_MAX_CONSECUTIVE_PREFILL_STEPS=16
    fi
    python3 -B - "$expected" <<'PY'
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import torch
from deepinfer import _C, envs

value = envs.DEEPINFER_MAX_CONSECUTIVE_PREFILL_STEPS
digest = sha256(Path(_C.__file__).read_bytes()).hexdigest()
if value != int(sys.argv[1]) or digest != os.environ['TASK18_EXPECTED_EXTENSION']:
    raise ValueError('The native extension or burst environment differs')
print(json.dumps({'extension_sha256': digest, 'max_consecutive_prefill_steps': value}), flush=True)
PY
done
PROBE
