"""Select the existing mHC implementation when the Decode small fast path is unqualified."""

import argparse
import hashlib
from pathlib import Path


SOURCE_SHA = "2b2aa72a62953d43c50bab00bfa7b46c96284411724023a474afa4589a2fa43b"
OLD = '''    if (_is_npu and x.dtype == torch.bfloat16 and x.is_contiguous()
            and tuple(x.shape[1:]) == (4, 5120) and x.shape[0] in (5,6,10,12,15,18,20,24)'''
NEW = '''    if (_is_npu and os.environ.get("SGLANG_A3_PD_DECODE_SMALL_MHC_FALLBACK") != "1"
            and x.dtype == torch.bfloat16 and x.is_contiguous()
            and tuple(x.shape[1:]) == (4, 5120) and x.shape[0] in (5,6,10,12,15,18,20,24)'''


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
