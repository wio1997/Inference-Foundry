"""Reduce the pinned DP2 launch's Engram gate allocation without changing KV capacity."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex


UVA_SHA = "e1d1a3ede48fd3e476c361aa2a8618a26fa6119161a7bf82697623d63d5968cf"
ENVTAG = "SGLANG_NPU_ENGRAM_GATE_CHUNK_ROWS"
CONTROL = f"{ENVTAG}=1024"


def render(launcher, candidate_rows):
    args = shlex.split(launcher)
    command = [item for item in args if re.search(r"(?<!\S)--dp-size[ \t]+2(?!\S)", item)]
    required = (
        "--tp-size 16",
        "--chunked-prefill-size 32768",
        "--max-running-requests 16",
        "--max-total-tokens 1100000",
        "--context-length 270336",
    )
    if len(command) != 1 or any(
        len(re.findall(rf"(?<!\S){re.escape(flag)}(?!\S)", command[0])) != 1 for flag in required
    ):
        raise ValueError("Expected the measured DP2 launch geometry and capacity")
    env = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(CONTROL)}(?![A-Za-z0-9_])")
    candidate = f"{ENVTAG}={candidate_rows}"
    changed, count = env.subn(candidate, launcher)
    if count != 1 or changed.replace(candidate, CONTROL, 1) != launcher:
        raise ValueError("Expected a single measured Engram gate setting")
    return changed


def prepare(launch, uva, output, candidate_rows):
    if sha256(uva.read_bytes()).hexdigest() != UVA_SHA:
        raise ValueError("Unexpected source for the Engram FP32 gate")
    before = launch.read_text()
    after = render(before, candidate_rows)
    with output.open("x") as stream:
        stream.write(after)
    return {
        "baseline_launch_sha256": sha256(launch.read_bytes()).hexdigest(),
        "candidate_launch_sha256": sha256(output.read_bytes()).hexdigest(),
        "gate_source_sha256": UVA_SHA,
        "env_contrast": {ENVTAG: [1024, candidate_rows]},
        "gate_tensor_allocation_mib": [rows * 4 * 5120 * 4 / 1024**2 for rows in (1024, candidate_rows)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("launch", "uva", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--candidate-rows", type=int, choices=(256, 512), default=256)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
