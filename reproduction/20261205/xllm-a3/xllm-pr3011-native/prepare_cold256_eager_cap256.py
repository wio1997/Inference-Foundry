"""Limit only the eager MegaMoE tile in the verified long-context xLLM model."""

import argparse
from hashlib import sha256
from pathlib import Path


SOURCE_SHA = "408c675e35a3dfb236ea5e8e9cf2ea60480b463916f9bcc264bb7809e3b7d521"
EAGER_CAPACITY = "capacity = self.max_tokens_per_rank if graph else min(self.max_tokens_per_rank, 512)"


def prepare(source, destination):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Expected the pinned 512-row eager overlay")
    text = raw.decode()
    if text.count(EAGER_CAPACITY) != 1:
        raise ValueError("Expected one capacity boundary")
    patched = text.replace(EAGER_CAPACITY, EAGER_CAPACITY.replace("512", "256"))
    compile(patched, destination.name, "exec")
    with destination.open("x") as stream:
        stream.write(patched)
    return sha256(destination.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(prepare(args.source, args.destination))
