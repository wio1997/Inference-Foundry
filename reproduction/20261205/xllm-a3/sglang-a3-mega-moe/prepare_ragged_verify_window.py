"""Backport the A3 INT64 selection fix from sgl-kernel-npu #1154."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA256 = "b58cd173d85d5e992dc442913eeba5f4e1d12ca5214bb1937992e935f374a282"
OLD_SELECTION = "    verify_id = tl.where(within == 0, anchor.to(tl.int64), draft.to(tl.int64))\n"
NEW_SELECTION = """    # Avoid the NPU Triton compiler's INT64 select predicate-width mismatch.
    is_anchor = (within == 0).to(tl.int64)
    verify_id = is_anchor * anchor.to(tl.int64) + (1 - is_anchor) * draft.to(tl.int64)
"""


def prepare(source: Path) -> str:
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected DSpark verify-window source in the pinned image")
    code = raw.decode()
    if code.count(OLD_SELECTION) != 1:
        raise ValueError("Expected one verify ID selection")
    revised = code.replace(OLD_SELECTION, NEW_SELECTION, 1)
    compile(revised, source.name, "exec")
    return revised


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    revised = prepare(args.source)
    with args.output.open("x") as stream:
        stream.write(revised)
