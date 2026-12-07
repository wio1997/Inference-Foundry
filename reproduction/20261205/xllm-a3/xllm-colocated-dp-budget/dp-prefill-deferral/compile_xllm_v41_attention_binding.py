"""Build the original V4.1 QLI/MLA bindings against the pinned new torch runtime."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch_npu
from torch.utils.cpp_extension import load


def build(source, output):
    npu = Path(torch_npu.__file__).resolve().parent
    sdk = Path("/usr/local/Ascend/cann-9.3.0")
    plugin_root = npu / "include/third_party/op-plugin"
    plugin_header = plugin_root / "op_plugin/utils/op_api_common_base.h"
    if not plugin_header.is_file():
        raise FileNotFoundError("Pinned torch_npu op_plugin C++ headers are unavailable")
    inputs = [source / "csrc/npu" / name for name in ("v41_quant_indexer.cpp", "v41_sparse_mla.cpp")]
    module = load(
        name="task18_xllm_v41_attention",
        sources=[str(path) for path in inputs],
        extra_include_paths=[str(source), str(npu / "include"), str(plugin_root), str(sdk / "include")],
        extra_cflags=["-O2"],
        extra_ldflags=["-ldl", "-lglog", "-L" + str(npu / "lib"), "-ltorch_npu",
                       "-Wl,-rpath," + str(npu / "lib")],
        build_directory=str(output),
        with_cuda=False,
        is_python_module=False,
        verbose=False,
    )
    operators = torch.ops.xllm_kernel
    operators.prepare_ascendc_v41_indexer()
    operators.prepare_ascendc_v41_mla()
    names = ("quant_lightning_indexer_v2", "quant_lightning_indexer_v2_metadata",
             "sparse_flash_mla", "sparse_flash_mla_metadata")
    inputs_sha = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    return {
        "scope": "CPU toolchain, schema registration and provider symbol resolution; no device operation",
        "torch_version": torch.__version__,
        "compiled_binding_sha256": hashlib.sha256(Path(module).read_bytes()).hexdigest(),
        "inputs_sha256": inputs_sha,
        "registered_schemas": {name: str(getattr(operators, name).default._schema) for name in names},
        "provider_symbols_resolved": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source.resolve(strict=True), args.output.resolve(strict=True)), indent=2))
