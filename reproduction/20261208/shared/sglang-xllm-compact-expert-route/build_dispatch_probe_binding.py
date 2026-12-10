"""Compile the pinned xLLM host adapter for the isolated EP16 device probe."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path


def build(root, static_logging=None):
    from torch.utils.cpp_extension import load
    import torch_npu

    npu = Path(torch_npu.__file__).parent
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    output = root / "torch-build"
    output.mkdir(exist_ok=True)
    os.environ["MAX_JOBS"] = "1"
    includes = [str(root), str(npu / "include"), str(npu / "include/third_party/op-plugin"),
                str(cann / "include")]
    cflags = ["-O2", "-fvisibility=hidden"]
    ldflags = [f"-L{npu / 'lib'}", f"-L{cann / 'lib64'}", "-ltorch_npu", "-ldl"]
    if static_logging is None:
        ldflags.append("-lglog")
    else:
        archive = (static_logging / "lib/libglog.a").resolve(strict=True)
        includes.append(str(static_logging / "include"))
        cflags.extend(("-DGLOG_STATIC_DEFINE=1", "-DC10_USE_GLOG=1"))
        ldflags.extend((str(archive), "-Wl,--exclude-libs,libglog.a"))
    binding = load(
        name="task18_compact_dispatch_probe",
        sources=[str(root / "dispatch_probe_module.cpp")],
        extra_cflags=cflags,
        extra_include_paths=includes,
        extra_ldflags=ldflags,
        build_directory=str(output),
        verbose=False,
    )
    artifact = Path(binding.__file__).resolve(strict=True)
    artifact.relative_to(output)
    return {
        "compiled_binding": artifact.relative_to(root).as_posix(),
        "sha256": sha256(artifact.read_bytes()).hexdigest(),
        "exports": [name for name in ("available", "dispatch") if hasattr(binding, name)],
        "scope": "Host extension compiled and imported. No accelerator workload or vendor operator call.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--static-logging", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    receipt = json.dumps(build(args.root.resolve(strict=True), args.static_logging), indent=2) + "\n"
    if args.receipt is None:
        print(receipt, end="")
    else:
        pending = args.receipt.with_suffix(".next")
        pending.write_text(receipt)
        pending.replace(args.receipt)
