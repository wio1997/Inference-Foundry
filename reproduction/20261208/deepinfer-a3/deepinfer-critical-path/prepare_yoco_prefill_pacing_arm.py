"""Prepare a DeepInfer YOCO AllToAll launcher that changes only the ANY interval."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


BASE_SHA256 = "43ab5f5b8bd3212bcdd8111d359e19b836e0c62e631957cf06f2e03b99a2dd61"
ENV_SOURCE = b"    source /deepinfer-source/deploy/ascend_910c/performance.env\n"
PACING_LINE = b"    export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=2\n"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(source, output):
    base = source.read_bytes()
    if digest(base) != BASE_SHA256 or base.count(ENV_SOURCE) != 1:
        raise ValueError("The current already-scored YOCO launcher differs from the reviewed source")
    if b"export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=" in base:
        raise ValueError("The launcher already overrides the selected pacing flag")
    amended = base.replace(ENV_SOURCE, ENV_SOURCE + PACING_LINE)
    subprocess.run(["bash", "-n"], input=amended, check=True)
    with output.open("xb") as stream:
        stream.write(amended)
    return {
        "source_sha256": digest(base),
        "candidate_sha256": digest(amended),
        "setting": "DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL",
        "observed_control_value": 1,
        "candidate": 2,
        "bash_syntax_validated": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))
