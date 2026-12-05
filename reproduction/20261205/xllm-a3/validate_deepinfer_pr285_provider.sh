#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
pool=$(realpath -- "${1:?Shared device lock directory is required}")
logical_device=${2:-0}
[[ "$logical_device" =~ ^([0-9]|1[0-5])$ ]]
provider=$(cat log/active-deepinfer-pr285-provider-binding-build.txt)
[[ "$provider" == "$root/deepinfer-pr285/operator-build."* ]]
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

mapfile -t installers < <(find "$provider/csrc/build" -maxdepth 1 -type f -name 'cann-ops-transformer*.run' -print)
mapfile -t bindings < <(find "$provider/vllm_ascend" -maxdepth 1 -type f -name 'vllm_ascend_C*.so' -print)
native="$provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
[[ ${#installers[@]} == 1 && ${#bindings[@]} == 1 && -s "$native" ]]

out=$(mktemp -d "$root/deepinfer-pr285/provider-device-check.XXXXXX")
printf '%s\n' "$out" >log/active-deepinfer-pr285-provider-device-check.txt
source "$root/acquire_910c_node.sh"
exclusive=0
runtime_args=(--runtime runc --network none --security-opt seccomp=unconfined
              --device "/dev/davinci$logical_device" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
if (($# == 1)); then
  acquire_910c_node "$pool" "$out/npu-before.txt" 2700
  exclusive=1
  runtime_args=(--runtime runc --network host --ipc private --shm-size 8g --privileged --cap-add IPC_LOCK)
else
  npu-smi info -m >"$out/device-map.txt"
  physical=$(awk -v logical="$logical_device" '$3 == logical && $5 == "Ascend910" {print $1}' "$out/device-map.txt")
  [[ "$physical" =~ ^[0-7]$ ]]
  mapfile -t siblings < <(awk -v physical="$physical" '$1 == physical && $5 == "Ascend910" {print $3}' "$out/device-map.txt")
  [[ ${#siblings[@]} == 2 ]]
  for sibling in "${siblings[@]}"; do
    [[ -f "$pool/$sibling" ]]
    exec {fd}<>"$pool/$sibling"
    if ! flock -n "$fd"; then
      printf 'Physical card %s has a held logical device lock for %s\n' "$physical" "$sibling" >&2
      exit 73
    fi
  done
  npu-smi info >"$out/npu-before.txt"
  if ! grep -Eq "No running processes found in NPU $physical[[:space:]]*\\|" "$out/npu-before.txt"; then
    printf 'Physical card %s ceased to be idle before the probe\n' "$physical" >&2
    exit 73
  fi
fi

docker run -i --rm "${runtime_args[@]}" --cpus 1 --memory 4g --label task=TASK-18 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e "ASCEND_RT_VISIBLE_DEVICES=$logical_device" -e "TASK18_ABI_EXCLUSIVE=$exclusive" \
  -e VLLM_BATCH_INVARIANT=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$provider:/provider:ro" -v "$out:/out" -w /provider --entrypoint /bin/bash "$image" -s <<'CHECK'
set -e
ulimit -c 0
source /usr/local/Ascend/cann-9.2.1/set_env.sh
vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
torch_npu_lib=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch_npu").origin).parent / "lib")')
test -r "$torch_npu_lib/libtorch_npu.so"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor/op_api/lib:$torch_npu_lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/provider${PYTHONPATH:+:$PYTHONPATH}"
python3 -u - <<'PY'
import ctypes
import importlib
import json
import os
from pathlib import Path

import torch
import torch_npu

device_count = torch.npu.device_count()
if os.environ['TASK18_ABI_EXCLUSIVE'] == '1':
    assert device_count > 0, 'The reserved node exposed no usable NPU'
else:
    assert device_count == 1, f'Provider probe mapped {device_count} NPUs, expected one'
torch.npu.set_device(0)
soc_name = ctypes.CDLL('libascendcl.so').aclrtGetSocName
soc_name.restype = ctypes.c_char_p
soc_name.argtypes = []
encoded_soc = soc_name()
assert encoded_soc and encoded_soc.startswith(b'Ascend910'), encoded_soc
extension = importlib.import_module('vllm_ascend.vllm_ascend_C')
assert Path(extension.__file__).resolve().parent == Path('/provider/vllm_ascend')
library = Path('/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so')
vendor = ctypes.CDLL(str(library))
symbols = ['aclnnSparseFlashMlaPacked', 'aclnnSparseFlashMlaPackedMetadata']
for name in symbols:
    getattr(vendor, name)
registered = [
    'dispatch_ffn_combine', 'npu_sparse_flash_mla', 'npu_sparse_flash_mla_metadata',
    'npu_quant_lightning_indexer_v2_metadata', 'npu_quant_lightning_indexer_v3',
    'npu_hc_pre_v3', 'npu_hc_post', 'npu_scatter_nd_update_sk',
]
for name in registered:
    getattr(torch.ops._C_ascend, name).default._schema
torch.npu.synchronize()
Path('/out/provider-abi-registration.json').write_text(json.dumps({
    'extension_imported': True, 'soc': encoded_soc.decode(), 'packed_acl_symbols': symbols,
    'torch_operator_schemas': registered, 'scope': 'one live 910C device; operator schemas and symbols',
}, indent=2) + '\n')
PY
CHECK
test -s "$out/provider-abi-registration.json"
install -m 0644 "$out/provider-abi-registration.json" "$provider/provider-abi-registration.json.next"
mv -f -- "$provider/provider-abi-registration.json.next" "$provider/provider-abi-registration.json"
sha256sum "${installers[0]}" "${bindings[0]}" "$native" "$provider/provider-abi-registration.json" > "$provider/operator-archives.sha256.next"
mv -f -- "$provider/operator-archives.sha256.next" "$provider/operator-archives.sha256"
