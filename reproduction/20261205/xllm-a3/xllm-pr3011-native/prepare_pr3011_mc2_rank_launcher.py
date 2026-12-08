"""Select the existing fused MC2 route for the exact xLLM #3011 A3 launcher."""

import argparse
from hashlib import sha256
from pathlib import Path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = args.source.read_bytes()
    if sha256(data).hexdigest() != "1c14db441013e759a355c2e265b136136f92d2347596e3d8a5343b085830fb30":
        raise ValueError("Unexpected rank launcher for the measured #3011 engine")
    anchor = b"common+=(--enable_mega_moe=true)"
    if data.count(anchor) != 1 or b"--enable_fused_mc2=1" not in data:
        raise ValueError("Expected one target MegaMoE switch and an enabled MC2 path")
    with args.output.open("xb") as stream:
        stream.write(data.replace(anchor, b"common+=(--enable_mega_moe=false)"))
