"""Read the real QuaRot safetensor and verify a repeated diagonal block."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quarot", type=Path)
    args = parser.parse_args()
    path = args.quarot
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        fields = json.loads(handle.read(header_size))
    item = fields["global_rotation"]
    dtype = {"F32": "<u4", "BF16": "<u2", "F16": "<u2"}[item["dtype"]]
    mask = np.iinfo(dtype).max >> 1
    dims = tuple(item["shape"])
    if len(dims) != 2 or dims[0] != dims[1]:
        raise ValueError("The configured global rotation is not a square matrix")
    weights = np.memmap(path, dtype=dtype, mode="r", offset=8 + header_size + item["data_offsets"][0], shape=dims)
    full_nonzero = sum(int(np.count_nonzero(np.bitwise_and(x, mask))) for x in np.array_split(weights, 32, axis=0))
    results = []
    for width in (32, 64, 128):
        if width > dims[0] or dims[0] % width:
            continue
        reference = weights[:width, :width]
        count = dims[0] // width
        equal_blocks = sum(
            bool(np.array_equal(weights[i:i+width, i:i+width], reference))
            for i in range(0, dims[0], width)
        )
        diagonal_nonzero = int(np.count_nonzero(np.bitwise_and(reference, mask))) * count
        results.append({"block_width":width,"identical_diagonal_blocks":equal_blocks,"blocks":count,
                        "exact_repeated_diagonal":equal_blocks==count and diagonal_nonzero==full_nonzero})
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    print(json.dumps({"shape":dims,"dtype":item["dtype"],"tensor_nonzeros":full_nonzero,
                      "source_file_sha256":digest,"candidates":results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
