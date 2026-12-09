"""Match DeepInfer's periodic scheduler statistics to its accepted client windows."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics


LINE = re.compile(r"\[INFO (?P<stamp>\d\d-\d\d \d\d:\d\d:\d\d) [^\]]+\] "
                  r"RANK (?P<rank>\d+), GPU \d+, step (?P<step>\d+), \[(?P<kind>stats|cpu|cuda)\] \((?P<fields>.+)\)")
RATE = re.compile(r"prefill_caching_rate \(GPU ([\d.]+)%\)")
TIMER = re.compile(r"([\w.:]+) cur([\d.]+)ms/mean([\d.]+)ms/max([\d.]+)ms/(\d+)calls/")
WANTED_TIMERS = {"engine_step:prefill", "engine_step:decode", "run_workers", "worker.post_process.sync",
                 "device_forward", "device_sample", "mlp"}


def samples(path, start, end, include_batch_sizes=False):
    year = datetime.fromtimestamp(start, timezone.utc).year
    rows = {}
    timers = {}
    with path.open(errors="replace") as stream:
        for line in stream:
            match = LINE.search(line)
            if not match:
                continue
            timestamp = datetime.strptime(f'{year}-{match["stamp"]}', "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            second = timestamp.timestamp()
            if second < start or second + 1 > end:
                continue
            fields = match["fields"]
            key = int(second), int(match["rank"]), int(match["step"])
            if match["kind"] == "stats":
                values = dict(field.partition(" ")[::2] for field in fields.split(" | "))
                rate = RATE.search(fields)
                if rate is None:
                    continue
                rows[key] = {
                    "utc_epoch_second": key[0], "rank": key[1], "step": key[2],
                    "is_prompt": values["is_prompt"] == "True",
                    "prefill_gpu_cached_percent_rolling": float(rate[1]),
                    "completion_tps_rolling": float(values["completion_TPS"]),
                    "verified_tokens_rolling": int(values["verified_tokens"]),
                    "accepted_tokens_rolling": int(values["accepted_tokens"]),
                }
                if include_batch_sizes:
                    rows[key]["current_batch_tokens"] = int(values["num_batched_tokens"].split("[", 1)[0])
            else:
                timers.setdefault(key, {}).update({
                    name: {"current_ms": float(current), "mean_ms": float(mean), "max_ms": float(peak), "calls": int(calls)}
                    for name, current, mean, peak, calls in TIMER.findall(fields) if name in WANTED_TIMERS
                })
    for key, row in sorted(rows.items()):
        yield {**row, "timers": timers.get(key, {})}


def audit(path, log, include_batch_sizes=False):
    raw = path.read_bytes()
    receipt = json.loads(raw)
    request, timing = receipt["request"], receipt["timing"]
    if not timing["SQLite_contained_by_CLI_wall"] or not receipt["steady_activity_passed"]:
        raise ValueError(f"Expected a steady client window: {path.name}")
    rows = list(samples(log, timing["SQLite_first_request_wall"], timing["SQLite_last_request_wall"],
                        include_batch_sizes))
    decode = [r for r in rows if not r["is_prompt"] and r["verified_tokens_rolling"]]
    result = {
        "input_tokens": request["input_tokens"], "phase": request["phase"],
        "request_receipt_sha256": hashlib.sha256(raw).hexdigest(),
        "client_duration_s": timing["duration_s"],
        "periodic_ranks": sorted({r["rank"] for r in rows}),
        "positive_gpu_prefix_rate_samples": sum(r["prefill_gpu_cached_percent_rolling"] > 0 for r in rows),
        "median_rolling_accepted_fraction_for_decode": statistics.median(
            r["accepted_tokens_rolling"] / r["verified_tokens_rolling"] for r in decode) if decode else None,
        "samples": rows,
    }
    if include_batch_sizes:
        per_mode = {}
        for label, is_prompt in (("prefill", True), ("decode", False)):
            counts = Counter(
                row["current_batch_tokens"] for row in rows if row["is_prompt"] == is_prompt
            )
            per_mode[label] = {
                "sample_count": sum(counts.values()),
                "tokens_histogram": dict(sorted(counts.items())),
                "maximum_current_batch_tokens": max(counts, default=None),
            }
        result["current_batch_tokens_sampled"] = per_mode
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_log", type=Path)
    parser.add_argument("phase_receipts", type=Path, nargs="+")
    parser.add_argument("--include-batch-sizes", action="store_true")
    args = parser.parse_args()
    print(json.dumps({
        "boundary": "Only whole seconds of the retained client window. Scheduler samples contain rolling counters.",
        "scope": "Periodic observations, without summing overlapping counter windows or inferring exact prefix hits from rounded rates.",
        "phases": [audit(path, args.engine_log, args.include_batch_sizes) for path in args.phase_receipts],
    }, indent=2))
