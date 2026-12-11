"""Arm a future native step after completions in the current cold-64K phase."""

import argparse
import json
from pathlib import Path
import re
from time import monotonic, sleep, time


HANDOFF = re.compile(rb"TASK18_EXTEND_HANDOFF tp=\d+ dp=\d+ prior=\d+ prior_mode=\w+ step=(\d+) [^\r\n]+ wall_ns=(\d+) before=-?\d+ after=-?\d+(?:\r?\n)")


def read_jsonl(file):
    if not file.is_file():
        return []
    complete_lines = file.read_bytes().split(b"\n")[:-1]
    return [json.loads(line) for line in complete_lines if line.strip()]


def eligible(boundaries, completions, host_log, now):
    starts = [event["wall_epoch_seconds"] for event in boundaries if event["phase"] == "formal"
              and event["stage"] == "before_CLI" and event["input_tokens"] == 65536]
    if not starts:
        return None
    start = max(starts)
    finished = [row for row in completions if row["snapshot_time"] >= start]
    if sum(row["finished_in_response"] for row in finished) < 2:
        return None
    earliest = min(row["snapshot_time"] for row in finished)
    recent = [(int(step), int(wall) / 1e9) for step, wall in HANDOFF.findall(host_log)
              if earliest <= int(wall) / 1e9 and -0.01 <= now - int(wall) / 1e9 < 0.75]
    if not recent:
        return None
    step, wall = max(recent)
    return {"min_native_step": step + 12, "source_step": step, "source_wall": wall,
            "formal_cli_wall": start, "first_observed_completion_wall": earliest,
            "completion_count_when_armed": sum(row["finished_in_response"] for row in finished)}


def arm(stage, terminal):
    runtime = stage / "runtime"
    target = runtime / "paired-device/arm.json"
    log = runtime / "baseline/sglang/server.log"
    deadline = monotonic() + 5400
    while monotonic() < deadline and not terminal.is_file():
        boundaries = list((runtime / "results/sglang").glob("*/phase_boundaries.jsonl"))
        if len(boundaries) != 1 or not log.is_file():
            sleep(3)
            continue
        with log.open("rb") as source:
            source.seek(max(0, log.stat().st_size - 32768))
            tail = source.read()
        data = eligible(read_jsonl(boundaries[0]), read_jsonl(runtime / "refill_completion_publication.jsonl"),
                        tail, time())
        if data:
            pending = target.with_suffix(".json.next")
            pending.write_text(json.dumps(data, indent=2) + "\n")
            pending.replace(target)
            return data
        sleep(0.25)
    raise RuntimeError("No current formal refill handoff could be armed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("terminal", type=Path)
    print(json.dumps(arm(**vars(parser.parse_args())), indent=2))
