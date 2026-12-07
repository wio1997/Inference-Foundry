"""Load both exact providers in the pinned image without a device."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(current_provider, current_binding, native_binding):
    current_provider = current_provider.resolve(strict=True)
    current_binding = current_binding.resolve(strict=True)
    native_binding = native_binding.resolve(strict=True)
    sidecar = native_binding.parent / "ascendc_opp/xllm_kernel/op_api/lib/libcust_opapi.so"
    if current_provider.samefile(sidecar):
        raise ValueError("Expected two independent operator API files")
    current = ctypes.CDLL(str(current_provider), mode=ctypes.RTLD_LOCAL)
    torch.ops.load_library(str(current_binding))
    torch.ops.load_library(str(native_binding))
    ops = torch.ops.xllm_kernel
    ops.prepare_ascendc_v41_indexer()
    ops.prepare_ascendc_v41_mla()
    loaded = {line.split(maxsplit=5)[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
    if str(current_provider) not in loaded or str(sidecar) not in loaded:
        raise ValueError("Both pinned API providers must stay mapped")
    extra = ctypes.CDLL(str(sidecar), mode=ctypes.RTLD_LOCAL)
    name = "aclnnXllmKernelQuantLightningIndexerV2Va"
    if not hasattr(extra, name) or hasattr(current, name):
        raise ValueError("Unexpected QLI V2 symbol ownership")
    return {"scope": "CPU symbol registration and simultaneous process mappings", "torch_version": torch.__version__,
            "current_provider_sha256": sha256(current_provider), "current_binding_sha256": sha256(current_binding),
            "native_provider_sha256": sha256(sidecar), "native_binding_sha256": sha256(native_binding),
            "both_provider_paths_mapped": True, "native_qli_mla_resolved": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("current_provider", "current_binding", "native_binding"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.current_provider, args.current_binding, args.native_binding), indent=2))
