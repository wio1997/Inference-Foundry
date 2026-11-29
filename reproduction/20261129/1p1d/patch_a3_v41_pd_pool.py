"""Expose the absent C128 component of the fixed 1017 A3 V4.1 pool to PD."""

import argparse
import hashlib
from pathlib import Path


SOURCE_SHA = "cca7e30952ee42ec36d17693d9f25e8cc8c5a3ef3d318ddeb586f6db5fb387d2"
ENTRY = "    def get_contiguous_buf_infos(self):\n"
ABSENT_C128 = '''    def get_c128_kv_buf_infos(self):
        # This pool's constructor permits only ratios 0, 1 and 2. Their
        # page data and index scales are exported by get_contiguous_buf_infos.
        if self.c128_kv_pool is not None or 128 in self.compression_ratios:
            raise RuntimeError("Unexpected C128 storage in the A3 V4.1 PD pool")
        return [], [], []

'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, args.source
    text = raw.decode()
    assert text.count(ENTRY) == 1
    result = text.replace(ENTRY, ABSENT_C128 + ENTRY, 1)
    compile(result, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(result)
    print(hashlib.sha256(result.encode()).hexdigest())


if __name__ == "__main__":
    main()
