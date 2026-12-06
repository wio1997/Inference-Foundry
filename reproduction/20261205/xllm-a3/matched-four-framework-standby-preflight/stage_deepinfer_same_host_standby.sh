#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
finish() {
    local status=$?
    printf '%s\n' "$status" >preflight.exit.next
    mv -f -- preflight.exit.next preflight.exit
}
trap finish EXIT
trap 'exit 143' TERM
model=$(realpath -- "$1")
datasets=$(realpath -- "$2")
reference=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
client=sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76
for ref in "$image" "$client"; do
    [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$ref") == "$ref arm64" ]]
done
python3 -B verify_deepinfer_standby.py "$root" "$model" "$datasets" "$reference" "$pool" "$legacy" >assets-preflight.json
host=$(cat deepinfer-pr285/host-runtime-moe-layout-ready.txt)
flash=$(cat deepinfer-pr285/flashmla-runtime-ready.txt)
deps=$(cat deepinfer-pr285/python-deps-ready.txt)
launcher=$(cat standby-launcher.path)
bash -n "$launcher"
timeout --kill-after=5 120 docker run --rm --runtime runc --network none --security-opt seccomp=unconfined \
    --cpus 2 --memory 8g --label task=TASK-18 --entrypoint /bin/bash \
    -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e DEEPINFER_ACCELERATOR=ascend -e DEEPINFER_ASCEND_DEVICE=910c \
    -e PYTHONPATH=/deepinfer-source:/flashmla:/python-deps \
    -v "$host/source:/deepinfer-source:ro" -v "$flash:/flashmla:ro" -v "$deps:/python-deps:ro" \
    "$image" -lc '
    set -e
    source /usr/local/Ascend/cann-9.2.1/set_env.sh
    torch_npu_lib=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec(\"torch_npu\").origin).parent / \"lib\")")
    export LD_LIBRARY_PATH="$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    python3 -c "import hashlib,json,torch; from pathlib import Path; from deepinfer import _C; from flash_mla.flash_mla_interface import FlashMLASchedMeta; binary=Path(_C.__file__).resolve(); assert binary.is_relative_to(\"/deepinfer-source/deepinfer/_so\") and hasattr(_C,\"engine\"); print(json.dumps(dict(extension_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),engine_loaded=True,flashmla_interface=FlashMLASchedMeta.__name__)))"
' >cpu-preflight.log 2>&1
python3 - <<'PY' >cpu-preflight.json
import json
from pathlib import Path
lines = Path("cpu-preflight.log").read_text().splitlines()
record, = (json.loads(line) for line in lines if line.startswith('{"extension_sha256":'))
assert record["engine_loaded"] is True and record["flashmla_interface"] == "FlashMLASchedMeta"
print(json.dumps(record, indent=2))
PY
