"""Replace the repeated query materialization in the scored packed Prefill arm."""

import argparse
from hashlib import sha256
from pathlib import Path


REFERENCE = "d1e41aac53d3bd9e63010b151022b8728e0db0b3ba58f962a478d013c6254d51"
ORIGINAL = "        tiled_q = query[start:end].repeat_interleave(pages_per_row, dim=0)"
REPLACEMENT = (
    "        expanded = query[start:end].unsqueeze(1).expand(-1, pages_per_row, -1, -1)\n"
    "        tiled_q = expanded.contiguous().view(page_count, heads, dim)"
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original = args.source.read_bytes()
    if sha256(original).hexdigest() != REFERENCE or original.decode().count(ORIGINAL) != 1:
        raise ValueError("Expected the packed attention source used for the formal result")
    candidate = original.decode().replace(ORIGINAL, REPLACEMENT)
    compile(candidate, args.output.name, "exec")
    with args.output.open("x") as destination:
        destination.write(candidate)
    print(sha256(candidate.encode()).hexdigest())
