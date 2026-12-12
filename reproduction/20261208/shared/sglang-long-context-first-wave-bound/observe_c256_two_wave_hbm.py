"""Collect read-only device memory snapshots for a cold two-wave pair."""

import argparse
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep, time_ns

from observe_local_query_startup import pids, summarize_snapshot


def observe(job, pid, output, input_tokens=262144):
    running_phases = {"starting-formal-service", f"cold-{input_tokens}-aisbench", f"{input_tokens // 1024}k-fixed-answers"}
    deadline = monotonic() + 5400
    while monotonic() < deadline and not (job / "pair.exit").exists():
        try:
            owner = Path("/proc", str(pid), "cwd").resolve(strict=True)
        except FileNotFoundError:
            return
        assert owner == job
        for arm in ("two-wave", "control"):
            path = job / f"{arm}.path"
            if not path.exists():
                continue
            stage = Path(path.read_text().strip()).resolve(strict=True)
            stage.relative_to(job)
            phase = stage / "formal.phase"
            if (stage / "formal.exit").exists() or not phase.exists():
                continue
            label = phase.read_text().strip()
            if label not in running_phases:
                continue
            name = (stage / "name").read_text().strip()
            before = pids(name)
            if not before:
                continue
            start = time_ns()
            try:
                result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=15, check=False)
            except subprocess.TimeoutExpired:
                continue
            end = time_ns()
            after = pids(name)
            owned = None if after is None else before | after
            snapshot = summarize_snapshot(result.stdout, owned)
            counts = {"owned": sum(p["owned"] is True for p in snapshot["processes"]),
                      "foreign": sum(p["owned"] is False for p in snapshot["processes"])}
            row = {"mode": arm, "runner_phase": label, "start_wall_ns": start, "end_wall_ns": end,
                   "npu_smi_exit": result.returncode, "ownership_verified": owned is not None,
                   "hbm_used_mib": snapshot["hbm_used_mib"], **counts}
            with output.open("a") as stream:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-tokens", type=int, choices=(65536, 131072, 262144), default=262144)
    args = parser.parse_args()
    observe(args.job.resolve(strict=True), args.pid, args.output, args.input_tokens)
