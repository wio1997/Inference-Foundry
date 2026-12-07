"""Merge the two compatible AscendC device indexes in a private runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil


INDEX = Path("op_impl/ai_core/tbe/kernel/config/ascend910_93/binary_info_config.json")
VENDORS = Path("qli-v3-install/packages/vendors")
OP = "XllmKernelDispatchFFNCombineOp"
QLI = "XllmKernelQuantLightningIndexerV3Va"
ADDED_DEVICE_PREFIX = Path("op_impl/ai_core/tbe/kernel/ascend910_93/xllm_kernel_dispatch_ffn_combine_op")
ADDED_OP_CONFIG = INDEX.with_name("xllm_kernel_dispatch_ffn_combine_op.json")
LAUNCHER = "32cce0a0a1ccfbe815248859215b7d496b057f725c9e807b5686ba074636996f"


def checksum(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def merge(runtime, source, bundle):
    base_vendor = runtime / VENDORS / "xllm_kernel"
    old = {p.relative_to(base_vendor): checksum(p) for p in base_vendor.rglob("*") if p.is_file()}
    new = {p.relative_to(source): checksum(p) for p in source.rglob("*") if p.is_file()}
    differences = {p for p in old.keys() & new.keys() if old[p] != new[p]}
    if differences != {INDEX}:
        raise ValueError("The QLI and FuseEP vendor packages disagree outside the device index")
    additions = new.keys() - old.keys()
    if not additions or any(not p.is_relative_to(ADDED_DEVICE_PREFIX) and p != ADDED_OP_CONFIG
                            for p in additions):
        raise ValueError("The FuseEP donor adds unexpected files")
    a = json.loads((base_vendor / INDEX).read_bytes())
    b = json.loads((source / INDEX).read_bytes())
    if set(a) != {QLI} or set(b) != {OP}:
        raise ValueError("Unexpected operator entries in the existing device indexes")
    if not all((source / p).is_file() and not (source / p).is_symlink() for p in additions):
        raise ValueError("Expected direct files for the FuseEP objects")

    shutil.copytree(runtime, bundle, symlinks=True)
    target = bundle / VENDORS / "xllm_kernel"
    for name in sorted(additions):
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)
        assert checksum(dest) == new[name]
    (target / INDEX).write_text(json.dumps({**a, **b}, indent=2) + "\n")

    bridge = bundle / "fused-ep-bridge"
    bridge.mkdir()
    return additions, bridge, old, new


def prepare_bundle(runtime, vendor, bridge_file, bundle):
    additions, bridge, old, new = merge(runtime, vendor, bundle)
    binding = bridge / "task18_xllm_fused_ep.so"
    shutil.copyfile(bridge_file, binding)
    (bridge / "ascendc_opp").symlink_to(Path("..") / VENDORS)
    relative = VENDORS / "xllm_kernel"
    recorded = (runtime / "runtime.sha256").read_text().splitlines()
    index_record = str(relative / INDEX)
    assert sum(line.endswith("  " + index_record) for line in recorded) == 1
    keep = [line for line in recorded if not line.endswith("  " + index_record)]
    changed = sorted([relative / INDEX, *(relative / p for p in additions), binding.relative_to(bundle)])
    for item in changed:
        keep.append(f"{checksum(bundle / item)}  {item}")
    (bundle / "runtime.sha256").write_text("\n".join(keep) + "\n")
    return {
        "shared_host_files": len(old.keys() & new.keys()) - 1,
        "added_fused_ep_files": len(additions),
        "operators": [QLI, OP],
        "opapi_sha256": old[Path("op_api/lib/libcust_opapi.so")],
        "bridge_sha256": checksum(binding),
        "runtime_manifest_sha256": checksum(bundle / "runtime.sha256"),
    }


def prepare_launcher(source, destination):
    if checksum(source) != LAUNCHER:
        raise ValueError("Expected the verified QLI V3 profiling launcher")
    original = source.read_text()
    anchor = "        -e XLLM_V41_NATIVE_QLI_V3=1\n"
    if original.count(anchor) != 1:
        raise ValueError("Could not find the provider overlay hook")
    overlay = '''        -e "XLLM_TASK18_FUSED_EP_PREFILL_LIBRARY=$grouped_runtime/fused-ep-bridge/task18_xllm_fused_ep.so"
        -e "PYTHONPATH=/task18-moe"
        -v "$driver/model-prefill:/task18-moe:ro"
        -v "$driver/model-prefill/deepseek-v4-prefill-candidate.py:$package/xllm/python/models/deepseek_v4.py:ro"
'''
    with destination.open("x") as stream:
        stream.write(original.replace(anchor, anchor + overlay, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("runtime", "vendor", "bridge", "bundle", "launcher", "new_launcher"):
        p.add_argument(item, type=Path)
    args = p.parse_args()
    receipt = prepare_bundle(args.runtime, args.vendor, args.bridge, args.bundle)
    prepare_launcher(args.launcher, args.new_launcher)
    print(json.dumps(receipt, indent=2))
