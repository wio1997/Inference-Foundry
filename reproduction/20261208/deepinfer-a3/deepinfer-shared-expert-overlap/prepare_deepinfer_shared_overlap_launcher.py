"""Add an opt-in switch and record the source used by the serving container."""

import argparse
from hashlib import sha256
from pathlib import Path

from prepare_deepinfer_shared_overlap import replace_once


REFERENCE = "2fb526ed65d278e396a655924a467890569a3c8c87e237cf530dfafab1dcc8c2"


def prepare(raw):
    if sha256(raw).hexdigest() != REFERENCE:
        raise ValueError("Expected the qualified packed-prefill launcher")
    text = raw.decode()
    env = '    -e "DEEPINFER_TASK18_SHARED_DECODE_OVERLAP=${DEEPINFER_TASK18_SHARED_DECODE_OVERLAP:-0}" \\\n'
    text = replace_once(text, '  -e "TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=', env +
                        '  -e "TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=')
    start = "    exec python3 -u /benchmark-adapter/task18_deepinfer_pr285.py"
    audit = r"""    python3 -c "
from hashlib import sha256
import json
import os
from pathlib import Path
p = Path(\"/deepinfer-source/deepinfer/model_executor/models/v4_modules/mlp.py\")
print(json.dumps(dict(mlp_sha256=sha256(p.read_bytes()).hexdigest(),
                      side_stream=os.environ[\"DEEPINFER_TASK18_SHARED_DECODE_OVERLAP\"])))
" >/run-task/shared-overlap-runtime.json
"""
    return replace_once(text, start, audit + start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    with args.destination.open("x") as output:
        output.write(prepare(args.reference.read_bytes()))
