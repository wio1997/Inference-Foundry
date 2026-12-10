"""Record NPU ownership and HBM during the existing vLLM startup check."""

import argparse
import datetime
import json
from pathlib import Path
import re
import subprocess
import time


def capture(name):
    npu = subprocess.check_output(["npu-smi", "info"], timeout=12, text=True)
    docker = subprocess.run(["docker", "inspect", "--format", "{{.Id}}", name],
                            timeout=8, text=True, capture_output=True)
    container = docker.stdout.strip() if docker.returncode == 0 else ""
    used_hbm = [int(value) for value in re.findall(r"(\d+)\s*/\s*65536", npu)]
    pids = []
    for line in npu.splitlines():
        cells = line.split("|")
        if len(cells) >= 5 and re.fullmatch(r"\s*\d+\s+\d+\s*", cells[1]) and cells[2].strip().isdigit():
            pids.append(int(cells[2]))
    ownership = {"own": 0, "other": 0, "gone": 0}
    for pid in set(pids):
        try:
            cgroup = Path(f"/proc/{pid}/cgroup").read_text()
        except FileNotFoundError:
            ownership["gone"] += 1
        else:
            ownership["own" if container and container in cgroup else "other"] += 1
    return {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "idle_physical": npu.count("No running processes found"),
            "max_hbm_used_mib": max(used_hbm, default=None),
            "logical_samples": len(used_hbm), **ownership}


def run(job, name):
    deadline = time.monotonic() + 1500
    while not (job / "comparison.exit").exists() and time.monotonic() < deadline:
        actual = job / "arm/actual-reference.path"
        if actual.is_file():
            stage = Path(actual.read_text().strip())
            generation = stage / "generation.json"
            if generation.is_file() and generation.stat().st_size:
                return
        try:
            print(json.dumps(capture(name)), flush=True)
        except (OSError, subprocess.SubprocessError) as exc:
            print(json.dumps({"sample_failure_type": type(exc).__name__}), flush=True)
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("name")
    run(**vars(parser.parse_args()))
