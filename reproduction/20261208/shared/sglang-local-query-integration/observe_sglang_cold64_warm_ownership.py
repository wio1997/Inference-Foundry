"""Sample candidate ownership and HBM during startup and warmup only."""

import argparse
import json
import os
from pathlib import Path
from runpy import run_path
import subprocess
from time import monotonic, sleep, time_ns


def observe(root, controller, snapshot_reader):
    helpers = run_path(str(snapshot_reader))
    candidate = root / "candidate"
    name_path = candidate / "name"
    results = candidate / "runtime/results/sglang"
    output = root / "startup-warm-ownership.jsonl"
    deadline = monotonic() + 1800
    while monotonic() < deadline:
        if (root / "trial.exit").is_file() or any(results.glob("*/65536_formal_command.json")):
            return
        try:
            os.kill(controller, 0)
        except ProcessLookupError:
            return
        if name_path.is_file():
            name = name_path.read_text().strip()
            before = helpers["pids"](name)
            if before:
                wall = time_ns()
                try:
                    reply = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=12)
                except subprocess.TimeoutExpired:
                    reply = None
                after = helpers["pids"](name)
                owned = before | after if after is not None else None
                snapshot = helpers["summarize_snapshot"](reply.stdout if reply is not None else "", owned)
                phase = candidate / "formal.phase"
                with output.open("a") as stream:
                    stream.write(json.dumps({"begin_wall_ns": wall, "end_wall_ns": time_ns(),
                                             "phase": phase.read_text().strip() if phase.is_file() else None,
                                             "npu_smi_exit": reply.returncode if reply is not None else None,
                                             "ownership_verified": owned is not None, **snapshot}) + "\n")
        sleep(12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("controller", type=int)
    parser.add_argument("snapshot_reader", type=Path)
    observe(**vars(parser.parse_args()))
