"""Audit sampled scheduler decode rows inside a qualified AISBench window."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median


DECODE = re.compile(
    r"^\[(?P<time>[0-9-]+ [0-9:]+) DP(?P<dp>\d+) TP\d+ EP\d+ PID\d+\] "
    r"Decode batch, #running-req: (?P<batch>\d+), .*?accept len: (?P<length>[0-9.]+), "
    r"accept rate: (?P<rate>[0-9.]+), (?:cap len: (?P<cap>[0-9.]+), )?"
    r"npu graph: (?P<graph>True|False), "
    r"gen throughput \(token/s\): (?P<tps>[0-9.]+), #queue-req: (?P<queue>\d+)"
)


def audit(directory, boundaries_path, input_tokens=65536):
    receipt = json.loads((directory / "formal-independent.json").read_bytes())
    formal, = (phase for phase in receipt["phases"] if phase["phase"] == "formal")
    if (formal["input_tokens"], formal["valid_requests"], formal["peak_client_concurrency"],
            formal["output_tokens_per_request"]) != (input_tokens, 32, 16, 1024):
        raise ValueError("Expected the accepted cold AISBench workload")
    if formal["steady_activity"]["observed_activity"]:
        raise ValueError("Expected the steady formal window")

    boundary_bytes = boundaries_path.read_bytes()
    events = [json.loads(line) for line in boundary_bytes.splitlines()]
    events = [event for event in events if event["phase"] == "formal" and event["input_tokens"] == input_tokens]
    before, after = (
        next(event["wall_epoch_seconds"] for event in reversed(events) if event["stage"] == stage)
        for stage in ("before_CLI", "after_CLI")
    )
    if not 0 < formal["client_duration_s"] <= after - before:
        raise ValueError("Formal CLI interval does not cover the accepted window")
    log_bytes = (directory / "server.log").read_bytes()
    groups = defaultdict(list)
    for line in log_bytes.decode(errors="replace").splitlines():
        match = DECODE.match(line)
        if not match:
            continue
        stamp = datetime.strptime(match["time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        if before <= stamp.timestamp() and stamp.timestamp() + 1 <= after:
            groups["singleton" if match["batch"] == "1" else "multi"].append(match.groupdict())
    if not groups:
        raise ValueError("No decode samples inside the accepted formal phase")

    summary = {}
    for group, records in groups.items():
        lengths = [float(record["length"]) for record in records]
        empty = [float(record["length"]) for record in records if record["queue"] == "0"]
        summary[group] = {
            "sample_count": len(records),
            "mean_accept_length": mean(lengths),
            "median_accept_length": median(lengths),
            "median_printed_tps": median(float(record["tps"]) for record in records),
            "empty_queue_count": len(empty),
            "empty_queue_median_accept_length": median(empty) if empty else None,
            "dp_counts": dict(Counter(record["dp"] for record in records)),
            "graph_counts": dict(Counter(record["graph"] for record in records)),
        }
        caps = Counter(record["cap"] for record in records if record["cap"] is not None)
        if caps:
            summary[group]["reported_cap_length_counts"] = dict(caps)
    return {
        "summary": summary,
        "server_log_sha256": sha256(log_bytes).hexdigest(),
        "boundary_sha256": sha256(boundary_bytes).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("phase_boundaries", type=Path)
    parser.add_argument("--input-tokens", type=int, default=65536)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.phase_boundaries, args.input_tokens), indent=2))
