"""Prepare a 512-row eager dispatch limit for the pinned xLLM MC2 path."""

import argparse
from hashlib import sha256
from pathlib import Path


def prepare(source):
    data = source.read_bytes()
    if sha256(data).hexdigest() != "6566c8c08637baa94f0ee5d0b8d4c8f3d0d6dd0d7b00c47f2ba434572385ad06":
        raise ValueError("Unexpected xLLM #3011 MC2 model source")
    code = data.decode()
    anchor = """        if not graph:
            assert self.mc2_dispatch_row_limit is not None
            tile_rows = min(tile_rows, self.mc2_dispatch_row_limit)
"""
    if code.count(anchor) != 1:
        raise ValueError("The eager-only collective tile boundary is ambiguous")
    result = code.replace(anchor, anchor.replace("min(tile_rows, self.mc2_dispatch_row_limit)",
                                                "min(tile_rows, self.mc2_dispatch_row_limit, 512)"))
    compile(result, str(source), "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepared = prepare(args.source)
    with args.output.open("x") as stream:
        stream.write(prepared)
