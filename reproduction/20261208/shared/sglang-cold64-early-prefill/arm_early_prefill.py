"""Arm the diagnostic at the formal AISBench phase boundary."""

import argparse
import json
from pathlib import Path
from time import monotonic, sleep


def arm(runtime, terminal):
    deadline = monotonic() + 3600
    while not terminal.exists() and monotonic() < deadline:
        for phase_file in (runtime / "results/sglang").glob("*/phase_boundaries.jsonl"):
            for line in phase_file.read_bytes().split(b"\n")[:-1]:
                row = json.loads(line)
                if (row["input_tokens"], row["phase"], row["stage"]) != (65536, "formal", "before_CLI"):
                    continue
                armed = {"cli_start_ns": round(row["wall_epoch_seconds"] * 1e9)}
                target = runtime / "early-prefill/arm.json"
                pending = target.with_suffix(".next")
                pending.write_text(json.dumps(armed) + "\n")
                pending.replace(target)
                return armed
        sleep(0.25)
    raise RuntimeError("Formal phase never armed the Prefill probe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("terminal", type=Path)
    print(json.dumps(arm(**vars(parser.parse_args())), indent=2))
