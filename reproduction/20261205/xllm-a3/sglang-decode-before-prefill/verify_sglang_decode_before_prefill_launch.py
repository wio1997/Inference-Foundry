"""Verify the candidate launch against an accepted Engram-only launch."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys


FLAG = "SGLANG_PUBLISH_DECODE_BEFORE_PREFILL=1"
SCHEDULER_TARGET = "/sglang/srt/managers/scheduler.py:ro"


def canonical(args, runtime):
    result = []
    for index, item in enumerate(args):
        previous = args[index - 1]
        if previous == "--name":
            item = "<CONTAINER>"
        elif previous == "--label" and item.startswith("task18.run="):
            item = "task18.run=<CONTAINER>"
        elif previous == "-v" and item.endswith(SCHEDULER_TARGET):
            item = "<SCHEDULER>:" + item.split(":", 1)[1]
        result.append(item.replace(str(runtime), "<RUNTIME>"))
    return result


def verify(launcher, runtime, control, scheduler, target):
    text = launcher.read_text()
    start = text.index("import hashlib, json, shlex, sys\n")
    end = text.index("\nPY\n", start)
    fragment = text[start:end]
    command = [sys.executable, "-c", fragment, runtime / "fusion-launch-argv.json", target,
               "task18-sglang-candidate-preview",
               "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517",
               "decode-before-prefill", scheduler]
    subprocess.run(command, check=True)
    base = shlex.split(control.read_text())
    candidate = shlex.split(target.read_text())
    flag, = (index for index, item in enumerate(candidate) if item == FLAG and candidate[index - 1] == "-e")
    mounts = [item for index, item in enumerate(candidate) if candidate[index - 1] == "-v"
              and item.endswith(SCHEDULER_TARGET)]
    assert len(mounts) == 1 and mounts[0].split(":", 1)[0] == str(scheduler)
    assert FLAG not in base
    args = candidate[:flag - 1] + candidate[flag + 1:]
    expected = canonical(base, control.parent.parent)
    actual = canonical(args, runtime)
    if expected != actual:
        differences = [i for i, (before, after) in enumerate(zip(expected, actual)) if before != after]
        raise ValueError(f"Launch differs outside approved positions: offsets={differences}, "
                         f"argument_counts={len(expected)}/{len(actual)}")
    return {
        "base_launch_sha256": hashlib.sha256(control.read_bytes()).hexdigest(),
        "effective_changes": ["scheduler mount", FLAG],
        "candidate_scheduler_sha256": hashlib.sha256(scheduler.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("launcher", "runtime", "control", "scheduler", "target"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(**vars(args))))


if __name__ == "__main__":
    main()
