"""Join observed Decode routes to the cold 128K client phases."""

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median, quantiles


EVENT = re.compile(
    r"TASK18_DECODE_ROUTE step=(\d+) phase=(\S+) route=(\S+) reason=(\S+) "
    r"rows=(\d+) padded_rows=(\d+) start_ns=(\d+) end_ns=(\d+)"
)


def pure_streaming_intervals(timestamps):
    events = sorted((row[column], state) for row in timestamps
                    for column, state in (("start", 0), ("first_token", 1), ("end", 2)))
    waiting = active = 0
    previous = events[0][0]
    windows = []
    for current, state in events:
        if waiting == 0 and active > 0 and current > previous:
            if windows and previous == windows[-1][1]:
                windows[-1] = (windows[-1][0], current)
            else:
                windows.append((previous, current))
        waiting += 1 if state == 0 else -1 if state == 1 else 0
        active += 1 if state == 1 else -1 if state == 2 else 0
        previous = current
    if waiting or active:
        raise ValueError("Incomplete request timestamps")
    return windows


def summary(samples):
    return {"samples": len(samples), "median_ms": median(samples),
            "p95_ms": quantiles(samples, n=100, method="inclusive")[94] if len(samples) > 1 else samples[0],
            "max_ms": max(samples)}


def route_report(path, origin_ns, client_duration_s, windows):
    raw = path.read_bytes()
    rows = EVENT.findall(raw.decode(errors="replace"))
    if not rows:
        raise ValueError(f"No observed executor routes in {path.name}")
    if [int(row[0]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Missing or repeated route sequence on {path.name}")
    starts = [lo for lo, _ in windows]
    formal = Counter()
    pure = Counter()
    host_ms = {}
    idle_ms = []
    previous_by_window = {}
    for _, phase, route, reason, actual, padded, begin, end in rows:
        begin_ns, end_ns = int(begin), int(end)
        lo, hi = ((n - origin_ns) / 1e9 for n in (begin_ns, end_ns))
        if not 0 <= lo <= hi <= client_duration_s:
            continue
        key = (phase, route, reason, int(actual), int(padded))
        formal[key] += 1
        index = bisect_right(starts, lo) - 1
        if index < 0 or hi > windows[index][1]:
            continue
        pure[key] += 1
        host_ms.setdefault(route, []).append((end_ns - begin_ns) / 1e6)
        previous = previous_by_window.get(index)
        if previous is not None and begin_ns >= previous:
            idle_ms.append((begin_ns - previous) / 1e6)
        previous_by_window[index] = end_ns
    if not formal or not pure:
        raise ValueError(f"No observed routes in one of the required client windows on {path.name}")
    return {"rank_log_sha256": sha256(raw).hexdigest(), "logged_steps": len(rows),
            "cap_reached": len(rows) >= 4096,
            "formal": [(*key, count) for key, count in sorted(formal.items())],
            "pure_streaming": [(*key, count) for key, count in sorted(pure.items())],
            "pure_host_call_by_route": {name: summary(samples) for name, samples in host_ms.items()},
            "pure_inter_call_gap": summary(idle_ms) if idle_ms else None}


def audit(run, sqlite_receipt):
    doc = json.loads(sqlite_receipt.read_bytes())
    phase, = (p for p in doc["phases"] if (p["phase"], p["input_tokens"]) == ("formal", 131072))
    if doc["engine"] != "xllm" or phase["valid_requests"] != 32 or phase["output_tokens_per_request"] != 1024:
        raise ValueError("Expected the diagnostic C16 cold 128K client request contract")
    source = (run / "aisbench/formal_131072_validated.json").read_bytes()
    if sha256(source).hexdigest() != phase["accepted_request_receipt_sha256"]:
        raise ValueError("The independent receipt names another formal window")
    origin_ns = round(json.loads(source)["timing"]["SQLite_first_request_wall"] * 1e9)
    windows = pure_streaming_intervals(phase["timestamps_s"])
    return {"scope": "Diagnostic host calls inside the recorded client phases. No device synchronization was added.",
            "boundary": "The observed host intervals are not NPU kernel times. Client streaming-only does not establish device-idle Prefill.",
            "tuple_fields": ["local_phase", "route", "rejection", "rows", "padded_rows", "count"],
            "pure_client_windows_s": windows,
            "pure_client_wall_s": sum(hi - lo for lo, hi in windows),
            "formal_client_receipt_sha256": sha256(source).hexdigest(),
            "ranks": {str(rank): route_report(run / f"rank-{rank}.log", origin_ns, phase["client_duration_s"], windows)
                      for rank in range(16)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("sqlite_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.sqlite_receipt), indent=2))
