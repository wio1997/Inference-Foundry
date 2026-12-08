"""Allow one additional local verification request in the graph workspace."""

import argparse
from hashlib import sha256
from pathlib import Path


SOURCE_SHA256 = "fa4d2d293fe7b4e24b6fe6532bddd971aad81bb4adf72b9c96f20c9fd9d158c4"
CAPACITY_ENV = "XLLM_TASK18_V41_DECODE_GRAPH_FIVE_LOCAL_REQUESTS"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one pinned executor anchor: {old.strip()}")
    return source.replace(old, new, 1)


def prepare(raw):
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the measured PR #3011 executor")
    source = raw.decode()
    anchor = "from __future__ import annotations\n"
    source = replace_once(source, anchor, anchor + "\nimport os\n")
    anchor = '''            batch_size_limit = config.get("acl_graph_decode_batch_size_limit")
'''
    source = replace_once(source, anchor, anchor + f'''            if (
                os.environ.get("{CAPACITY_ENV}") == "1"
                and model_type == "deepseek_v41"
                and dp_size == 4
                and max_seqs_per_batch == 16
                and _decode_batch_width(config) == 5
                and (batch_size_limit is None or int(batch_size_limit) >= 5)
            ):
                # One DP group can hold five requests even while the client is C16.
                # This reserves graph rows without extending scheduler admission.
                max_local_seqs = 5
                logger.info("TASK18 V4.1 Decode graph reserves %d local verification requests", max_local_seqs)
''')
    compile(source, "executor.py", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = prepare(args.source.read_bytes())
    with args.output.open("x") as output:
        output.write(result)
