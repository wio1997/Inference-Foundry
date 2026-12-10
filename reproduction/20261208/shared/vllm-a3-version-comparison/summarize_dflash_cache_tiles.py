"""Identify DFlash context tile sizes from the cached Triton IR."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


KERNEL = "_prepare_dflash_inputs_kernel"
CONTEXT_RANGE = re.compile(r"%ctx_lane\s*=\s*tt\.make_range\s*\{end = (\d+)\s*:")


def inspect(cache):
    entries = []
    for ir in sorted(cache.glob(f"*/{KERNEL}.ttir")):
        binary = ir.with_suffix(".npubin")
        metadata_path = ir.with_suffix(".json")
        if not binary.is_file() or not metadata_path.is_file():
            continue
        code = ir.read_bytes()
        block = CONTEXT_RANGE.search(code.decode())
        if block is None:
            raise ValueError(f"Missing context range in cache entry {ir.parent.name}")
        metadata = json.loads(metadata_path.read_bytes())
        entries.append({
            "context_block_size": int(block[1]),
            "cache_key": ir.parent.name,
            "ir_sha256": sha256(code).hexdigest(),
            "device_binary_sha256": sha256(binary.read_bytes()).hexdigest(),
            "target_arch": metadata["target_arch"],
            "triton_version": metadata["triton_version"],
        })
    return {
        "kernel": KERNEL,
        "entries": sorted(entries, key=lambda entry: (entry["context_block_size"], entry["cache_key"])),
        "scope": "Compiled cache objects seen at inspection time. A tile size can have several "
                 "specializations. The benchmark steady-activity check determines score eligibility.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(json.dumps(inspect(parser.parse_args().cache), indent=2))
