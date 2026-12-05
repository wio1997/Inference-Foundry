#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
pool=$(realpath -- "${1:?Shared pool lock directory is required}")
runtime=$(cat deepinfer-pr285/host-runtime-moe-layout-ready.txt)
provider=$(cat log/active-deepinfer-pr285-provider-binding-build.txt)
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ "$runtime" == "$root/deepinfer-pr285/host-runtime.moe."* && "$provider" == "$root/deepinfer-pr285/operator-build."* ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
sha256sum -c "$runtime/moe-layout.sha256"
sha256sum -c "$provider/operator-archives.sha256"

out=$(mktemp -d "$root/deepinfer-pr285/moe-layout-probe.XXXXXX")
printf '%s\n' "$out" >log/active-deepinfer-moe-layout-probe.txt
source "$root/acquire_910c_node.sh"
acquire_910c_node "$pool" "$out/npu-before.txt" 120

docker run --rm --runtime ascend --network host --ipc host --cpus 2 --memory 8g --label task=TASK-18 \
  --security-opt seccomp=unconfined -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e PYTHONPATH=/provider -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$provider:/provider:ro" -v "$runtime/source:/candidate:ro" \
  -v "$root/check_deepinfer_moe_layout.py:/check.py:ro" --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann-9.2.1/set_env.sh
    vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
    torch_npu_lib=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec(\"torch_npu\").origin).parent / \"lib\")")
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$vendor/op_api/lib:$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec python3 /check.py /candidate/deepinfer/model_executor/models/v4_modules/mlp.py
  ' > "$out/equality.json"
test -s "$out/equality.json"
cat "$out/equality.json"
