"""Match DeepInfer's periodic scheduler statistics to its accepted client windows."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics


LINE = re.compile(r"\[INFO (?P<stamp>\d\d-\d\d \d\d:\d\d:\d\d) [^\]]+\] "
                  r"RANK (?P<rank>\d+), GPU \d+, step (?P<step>\d+), \[stats\] \((?P<fields>.+)\)")
RATE = re.compile(r"prefill_caching_rate \(GPU ([\d.]+)%\)")


def samples(path, start, end):
    year = datetime.fromtimestamp(start, timezone.utc).year
    for line in path.open(errors="replace"):
        match = LINE.search(line)
        if not match:
            continue
        timestamp = datetime.strptime(f'{year}-{match["stamp"]}', "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        second = timestamp.timestamp()
        if second < start or second + 1 > end:
            continue
        fields = match["fields"]
        values = dict(field.partition(" ")[::2] for field in fields.split(" | "))
        rate = RATE.search(fields)
        if rate is None:
            continue
        yield {
            "utc_epoch_second": int(second), "rank": int(match["rank"]), "step": int(match["step"]),
            "is_prompt": values["is_prompt"] == "True", "prefill_gpu_cached_percent_rolling": float(rate[1]),
            "completion_tps_rolling": float(values["completion_TPS"]),
            "verified_tokens_rolling": int(values["verified_tokens"]),
            "accepted_tokens_rolling": int(values["accepted_tokens"]),
        }


def audit(path, log):
    raw = path.read_bytes()
    receipt = json.loads(raw)
    request, timing = receipt["request"], receipt["timing"]
    if not timing["SQLite_contained_by_CLI_wall"] or not receipt["steady_activity_passed"]:
        raise ValueError(f"Expected a steady client window: {path.name}")
    rows = list(samples(log, timing["SQLite_first_request_wall"], timing["SQLite_last_request_wall"]))
    decode = [r for r in rows if not r["is_prompt"] and r["verified_tokens_rolling"]]
    return {
        "input_tokens": request["input_tokens"], "phase": request["phase"],
        "request_receipt_sha256": hashlib.sha256(raw).hexdigest(),
        "client_duration_s": timing["duration_s"],
        "periodic_ranks": sorted({r["rank"] for r in rows}),
        "positive_gpu_prefix_rate_samples": sum(r["prefill_gpu_cached_percent_rolling"] > 0 for r in rows),
        "median_rolling_accepted_fraction_for_decode": statistics.median(
            r["accepted_tokens_rolling"] / r["verified_tokens_rolling"] for r in decode) if decode else None,
        "samples": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_log", type=Path)
    parser.add_argument("phase_receipts", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({
        "boundary": "Only whole seconds of the retained client window. Scheduler samples contain rolling counters.",
        "scope": "Periodic observations, without summing overlapping counter windows or inferring exact prefix hits from rounded rates.",
        "phases": [audit(path, args.engine_log) for path in args.phase_receipts],
    }, indent=2))
