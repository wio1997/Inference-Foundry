"""Collect device memory and process ownership before formal requests start."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep, time_ns


def pids(container):
    try:
        result = subprocess.run(["docker", "top", container, "-eo", "pid"], capture_output=True,
                                text=True, timeout=8, check=False)
    except subprocess.TimeoutExpired:
        return None
    if result.returncode:
        return None
    return {int(value.strip()) for value in result.stdout.splitlines()[1:] if value.strip().isdigit()}


def summarize_snapshot(data, owned):
    hbm = [int(value) for value in re.findall(r"(\d+)\s*/\s*65536", data)]
    processes = []
    for line in data.splitlines():
        fields = [value.strip() for value in line.split("|")[1:-1]]
        if len(fields) != 4 or not re.fullmatch(r"\d+\s+\d+", fields[0]) or not fields[1].isdigit():
            continue
        card, chip = map(int, fields[0].split())
        pid = int(fields[1])
        processes.append({"card": card, "chip": chip, "pid": pid, "owned": None if owned is None else pid in owned,
                          "memory_mib": int(fields[3]) if fields[3].isdigit() else None})
    return {"hbm_used_mib": hbm, "processes": processes}


def observe(stage, pid, output):
    name = (stage / "name").read_text().strip()
    markers = {"waiting-model-smoke", "waiting-previous-formal", "acquiring-full-node"}
    deadline = monotonic() + 10800
    while monotonic() < deadline:
        if (stage / "formal.exit").is_file():
            return
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        phase = stage / "formal.phase"
        label = phase.read_text().strip() if phase.is_file() else "waiting-model-smoke"
        if label in markers:
            sleep(15)
            continue
        if label != "starting-formal-service":
            return
        before = pids(name)
        try:
            reply = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=20, check=False)
        except subprocess.TimeoutExpired:
            reply = None
        after = pids(name)
        owned = None if before is None or after is None else before | after
        row = {"wall_ns": time_ns(), "npu_smi_exit": None if reply is None else reply.returncode,
               "ownership_verified": owned is not None, **summarize_snapshot("" if reply is None else reply.stdout, owned)}
        with output.open("a") as stream:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    observe(**vars(parser.parse_args()))
