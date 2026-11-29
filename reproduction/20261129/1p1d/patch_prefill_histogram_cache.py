"""Release idle NPU allocator blocks before creating the first histogram communicator."""

import argparse
import hashlib
from pathlib import Path


SOURCE_SHA = "176f9e55f3b0c1d8db2f9d391e083a4bceb6c19242d84259f9151220bfefa449"
OLD = "    if key not in _histogram_groups:\n        ranks = dist.get_process_group_ranks(group)"
NEW = '''    if key not in _histogram_groups:
        # First large eager Prefill allocates this communicator outside the
        # caching allocator. Release idle blocks so HCCL can reserve memory.
        torch.npu.empty_cache()
        ranks = dist.get_process_group_ranks(group)'''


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
