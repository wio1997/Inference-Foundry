"""Accept 8 DP metadata slots with the existing 16-EP received-row bound."""

import argparse
import hashlib
from pathlib import Path


SOURCE_SHA = "176f9e55f3b0c1d8db2f9d391e083a4bceb6c19242d84259f9151220bfefa449"
OLD = '''    if len(global_num_tokens) != 4 or any(not isinstance(n, int) or n < 0 for n in global_num_tokens):
        raise ValueError('Expected current four-DP CPU token counts')'''
NEW = '''    # Both attention layouts partition the same 16 EP ranks. The capacity
    # bound below uses the maximum full-row count, regardless of DP width.
    if len(global_num_tokens) not in (4, 8) or any(not isinstance(n, int) or n < 0 for n in global_num_tokens):
        raise ValueError('Expected current four- or eight-DP CPU token counts')'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, args.source
    source = raw.decode()
    assert source.count(OLD) == 1
    result = source.replace(OLD, NEW, 1)
    compile(result, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(result)
    print(hashlib.sha256(result.encode()).hexdigest())


if __name__ == "__main__":
    main()
