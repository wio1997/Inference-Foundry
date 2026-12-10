"""Check host-side loading of the compact dispatch package in SGLang."""

import argparse
import ctypes
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys


def check(binding_root, vendor):
    import torch
    import torch_npu

    opapi = vendor / "op_api/lib/libcust_opapi.so"
    library = ctypes.CDLL(str(opapi))
    exports = ["aclnnXllmKernelDispatchGmmCombineDecodeGetWorkspaceSize",
               "aclnnXllmKernelDispatchGmmCombineDecode"]
    assert all(hasattr(library, name) for name in exports)
    info = json.loads((binding_root / "binding-build.json").read_bytes())
    expected = (binding_root / info["compiled_binding"]).resolve(strict=True)
    assert sha256(expected.read_bytes()).hexdigest() == info["sha256"]
    sys.path.insert(0, str(expected.parent))
    module = importlib.import_module("task18_compact_dispatch_probe")
    assert Path(module.__file__).resolve(strict=True) == expected
    assert all(hasattr(module, name) for name in ("available", "dispatch"))
    return {
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "binding_sha256": info["sha256"], "opapi_sha256": sha256(opapi.read_bytes()).hexdigest(),
        "opapi_exports": exports, "binding_exports": ["available", "dispatch"],
        "scope": "Host import and dynamic symbols on the SGLang CANN 9.2 image. No device operator executed.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding_root", type=Path)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    receipt = json.dumps(check(args.binding_root.resolve(strict=True), args.vendor.resolve(strict=True)),
                         indent=2) + "\n"
    if args.receipt is None:
        print(receipt, end="")
    else:
        pending = args.receipt.with_suffix(".next")
        pending.write_text(receipt)
        pending.replace(args.receipt)
