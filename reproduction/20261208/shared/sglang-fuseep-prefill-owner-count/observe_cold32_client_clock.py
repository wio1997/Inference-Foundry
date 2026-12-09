"""Read the live benchmark and service monotonic clock implementation and namespace."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

CLOCKS = r"""
import json, os, time
clock = {
    "time_namespace": os.readlink("/proc/self/ns/time"),
    "monotonic": time.get_clock_info("monotonic").implementation,
    "perf_counter": time.get_clock_info("perf_counter").implementation,
}
"""

AIS_SOURCE = CLOCKS + r"""
import hashlib
import importlib.util
from pathlib import Path
import re
root = Path(next(iter(importlib.util.find_spec("ais_bench").submodule_search_locations)))
sources = []
for path in sorted((root / "benchmark/models").rglob("*.py")):
    raw = path.read_bytes()
    text = raw.decode()
    entries = [
        {"line": i, "code": line.strip()}
        for i, line in enumerate(text.splitlines(), 1)
        if re.search(r"\bclass VLLMCustomAPI\b|\b(?:perf_counter|monotonic)\(", line)
    ]
    if entries:
        sources.append({"file": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(raw).hexdigest(), "entries": entries})
clock["model_sources"] = sources
print(json.dumps(clock))
"""


def docker(*args, payload=None):
    return subprocess.run(["docker", *args], input=payload, check=True, text=True,
                          capture_output=True, timeout=12).stdout


def clock_pair(job):
    stage = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    server = (stage / "name").read_text().strip()
    process = int((job / "run.pid").read_text())
    deadline = time.monotonic() + 1000
    while time.monotonic() < deadline:
        if (job / "run.exit").is_file():
            raise RuntimeError("The trace ended before its AISBench client's clock could be observed")
        os.kill(process, 0)
        for result in (stage / "runtime/results/sglang").glob("*_sglang"):
            names = docker("ps", "--filter", f"label=archive.run={result.name}", "--format", "{{.Names}}").splitlines()
            if not names:
                continue
            client, = names
            server_clock = json.loads(docker("exec", "-i", server, "python3", "-B", "-",
                                            payload=CLOCKS + "print(json.dumps(clock))"))
            client_clock = json.loads(docker(
                "exec", "-i", client, "sh", "-ec",
                'entry=$(command -v ais_bench); interp=$(sed -n "1s/^#!//p" "$entry"); exec "$interp" -B -',
                payload=AIS_SOURCE))
            return {"run_directory": result.name, "service_runtime": server_clock, "aisbench_runtime": client_clock}
        time.sleep(4)
    raise TimeoutError("No live AISBench instance was found for the exact trace job")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    print(json.dumps(clock_pair(args.job), ensure_ascii=False, indent=2))
