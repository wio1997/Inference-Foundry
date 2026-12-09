"""Bound retained host-scheduler time in the selected DeepInfer formal windows."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

SOURCES = {
    32768: ("642fc3c9fddc9da883a84eaa747707009101105736c13f033742d57b20a7b836", 367.74565785364604),
    65536: ("d0fd9f86d9fd92d87e39dbe18951007a44e3241b54248a999e55fd2220223232", 222.2638891950152),
    131072: ("b69e33835a55c79570b700c3a28a82db9e98c0062040fcbb04665128df15f4fb", 131.04878132210175),
    262144: ("88fcdcba02995328a1d6baa0b1e004c30a1dbb366fffa4b1b7ad1c6060fcb5f4", 80.05904708303996),
}
LEADERS = (0, 4, 8, 12)
FIELD = re.compile(r"([A-Za-z0-9_.:-]+) cur[\d.]+ms/mean([\d.]+)ms/max[\d.]+ms/(\d+)calls")


def snapshots(path, year, parse_line):
    result = {}
    log_sha = sha256()
    with path.open("rb") as source:
        for line in source:
            log_sha.update(line)
            plot = parse_line.search(line.decode(errors="replace"))
            if not plot:
                continue
            stamp, rank, step, kind, payload = plot.groups()
            rank, step = int(rank), int(step)
            if not (rank in LEADERS and kind == "cpu"):
                continue
            date = datetime.strptime(f"{year}-{stamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            counters = {}
            for segment in payload.split(" | "):
                match = FIELD.match(segment.strip())
                if match:
                    label, avg, count = match.groups()
                    counters[label] = {"mean_ms": float(avg), "calls": int(count)}
            result[rank, step] = {"end_epoch_seconds": date.timestamp(), "counters": counters}
    return result, log_sha.hexdigest()


def sampled_windows(rows, start, end):
    out = []
    for step in sorted({step for _, step in rows}):
        keys = [(rank, step) for rank in LEADERS]
        if not all(key in rows for key in keys) or not all((rank, step - 100) in rows for rank in LEADERS):
            continue
        starts = [rows[rank, step - 100]["end_epoch_seconds"] for rank in LEADERS]
        ends = [rows[key]["end_epoch_seconds"] for key in keys]
        # Keep only complete preceding 100-step intervals, with a margin for the
        # second-resolution log stamps around both client-window boundaries.
        if min(starts) < start + 1 or max(ends) > end - 1:
            continue
        cpu = {rank: rows[rank, step]["counters"] for rank in LEADERS}
        if any(cpu[rank].get("schedule", {}).get("calls") != 100 for rank in LEADERS):
            continue
        out.append({"end_step": step, "interval_start_seconds": min(starts) - start,
                    "interval_end_seconds": max(ends) - start,
                    "leaders": {rank: {k: v for k, v in counters.items() if k in (
                        "schedule", "schedule:cpp", "engine_step:prefill", "engine_step:decode", "run_workers")}
                                for rank, counters in cpu.items()}})
    return out


def summarize(root, profile, parse_line):
    expected, reference_tps = SOURCES[profile]
    data = (root / f"aisbench/formal_{profile}_validated.json").read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong selected formal receipt for {profile}")
    source = json.loads(data)
    req, timing = (source[k] for k in ("request", "timing"))
    if (req["input_tokens"], req["successful"], req["output_tokens"], req["max_concurrency"]) != (profile, 32, 1024, 16):
        raise ValueError("The workload did not meet the benchmark contract")
    if not source["steady_activity_passed"] or not req["exact_actual_inputs_match_shared_dataset"]:
        raise ValueError("Expected a qualified frozen-input run")
    start, end = (timing[k] for k in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    raw, log_sha = snapshots(root / "engine.log", datetime.fromtimestamp(start, timezone.utc).year, parse_line)
    windows = sampled_windows(raw, start, end)
    if not windows:
        raise ValueError("No complete scheduler timer windows retained")
    totals = {rank: sum(window["leaders"][rank]["schedule"]["calls"]
                        * (window["leaders"][rank]["schedule"]["mean_ms"] + 0.05)
                        for window in windows) / 1000 for rank in LEADERS}
    wall = timing["duration_s"]
    return {"input_tokens": profile, "formal_receipt_sha256": expected, "engine_log_sha256": log_sha,
            "formal_client_wall_seconds": wall, "reference_vllm_output_tps": reference_tps,
            "required_wall_reduction_seconds": wall - 32768 / reference_tps,
            "sampled_scheduler_steps_per_leader": 100 * len(windows),
            "sampled_per_leader_inclusive_schedule_seconds_upper_estimate": totals,
            "sampled_all_leader_schedule_seconds_sum_upper_estimate": sum(totals.values()),
            "windows": windows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timer_tools", type=Path)
    parser.add_argument("runs", nargs=4, type=Path)
    a = parser.parse_args()
    line = run_path(str(a.timer_tools))["LOG"]
    print(json.dumps({"scope": "Complete formal-window host timer samples only. The sum across DP leaders deliberately ignores overlap and adds 0.05 ms per call for printed one-decimal rounding. Unsampled intervals and device waits are not estimated.",
                      "profiles": [summarize(root, n, line) for n, root in zip(SOURCES, a.runs)]}, indent=2))
