#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
source_marker="$root/deepinfer-pr285/provider-inputs/source-ready.txt"
sources=$(cat -- "$source_marker")
[[ "$sources" == "$root/deepinfer-pr285/provider-inputs/"* && -s "$sources/csrc/build.sh" ]]

deadline=$((SECONDS + 65000))
for job in vllm-reference-single xllm-engram-gate-512-queue xllm-smoke-pr2844 xllm-aisbench-pr2844; do
  until [[ -s "log/$job.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 40
  done
done
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

build=$(mktemp -d -- "$root/deepinfer-pr285/operator-build.XXXXXX")
cp -a -- "$sources/." "$build/"
previous=$(cat log/active-deepinfer-pr285-operator-build.txt)
[[ "$previous" == "$root/deepinfer-pr285/operator-build."* && -s "$previous/operator-archives.sha256" ]]
cp -a -- "$previous/csrc/build_cache" "$build/csrc/"
if [[ -d "$previous/csrc/third_party/pkg" ]]; then
  mkdir -p "$build/csrc/third_party/pkg"
  cp -an -- "$previous/csrc/third_party/pkg/." "$build/csrc/third_party/pkg/"
fi
printf '%s\n' "$build" > log/active-deepinfer-pr285-provider-binding-build.txt
docker run -i --rm --runtime runc --network host --cpus 12 --memory 64g --label task=TASK-18 \
  --security-opt seccomp=unconfined -e http_proxy -e https_proxy -e no_proxy -e NO_PROXY \
  -e MAX_JOBS=8 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v "$build:$build" -w "$build" --entrypoint /bin/bash "$image" -s <<'BUILD'
    set -e
    source /usr/local/Ascend/cann-9.2.1/set_env.sh
    test "$(uname -m)" = aarch64
    command -v cmake
    command -v g++
    command -v bisheng
    cmake --version
    export SOC_VERSION=ascend910_9391 VLLM_BATCH_INVARIANT=0 COMPILE_CUSTOM_KERNELS=1
    export SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0
    python3 - <<'PY'
from pathlib import Path

builder = Path('csrc/build_aclnn.sh')
source = builder.read_text()
anchor = 'elif [[ "$SOC_VERSION" =~ ^ascend910_93 ]]; then'
next_platform = 'elif [[ "$SOC_VERSION" =~ ^ascend950 ]]; then'
start = source.index(anchor)
end = source.index(next_platform, start)
block = source[start:end]
metadata = '        "sparse_flash_mla_metadata"\n'
assert block.count(metadata) == 1
extra = '        "sparse_flash_mla_packed"\n        "sparse_flash_mla_packed_metadata"\n'
builder.write_text(source[:start] + block.replace(metadata, metadata + extra) + source[end:])
PY
    python3 setup.py build_py --build-lib "$PWD/binding-build-lib"
    python3 setup.py build_ext --inplace
    provider="$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
    torch_npu_lib=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch_npu").origin).parent / "lib")')
    test -r "$torch_npu_lib/libtorch_npu.so"
    export ASCEND_CUSTOM_OPP_PATH="$provider${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$provider/op_api/lib:$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
    python3 - <<'PY'
import ctypes
import importlib
import json
from pathlib import Path

import torch

extension = importlib.import_module('vllm_ascend.vllm_ascend_C')
assert Path(extension.__file__).resolve().parent == Path.cwd() / 'vllm_ascend'
provider = Path('vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so').resolve()
native = ctypes.CDLL(str(provider))
symbols = ['aclnnSparseFlashMlaPacked', 'aclnnSparseFlashMlaPackedMetadata']
for name in symbols:
    getattr(native, name)
registered = [
    'dispatch_ffn_combine', 'npu_sparse_flash_mla', 'npu_sparse_flash_mla_metadata',
    'npu_quant_lightning_indexer_v2_metadata', 'npu_quant_lightning_indexer_v3',
    'npu_hc_pre_v3', 'npu_hc_post', 'npu_scatter_nd_update_sk',
]
for name in registered:
    getattr(torch.ops._C_ascend, name).default._schema
Path('provider-abi-registration.json').write_text(json.dumps({
    'extension_imported': True, 'packed_acl_symbols': symbols, 'torch_operator_schemas': registered,
    'scope': 'CPU extension import and symbol registration in the fixed runtime image'}, indent=2) + '\n')
PY
BUILD
mapfile -t packages < <(find "$build/csrc/build" -maxdepth 1 -type f -name 'cann-ops-transformer*.run' -print | sort)
mapfile -t bindings < <(find "$build/vllm_ascend" -maxdepth 1 -type f -name 'vllm_ascend_C*.so' -print | sort)
[[ ${#packages[@]} == 1 && ${#bindings[@]} == 1 && -s "$build/provider-abi-registration.json" ]]
sha256sum "${packages[@]}" "${bindings[@]}" "$build/provider-abi-registration.json" > "$build/operator-archives.sha256"
