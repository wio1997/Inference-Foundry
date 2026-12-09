"""Validate the mixed stdout of the 16-rank W8A8 Prefill route probe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


def parse_stdout(log):
    decoder = json.JSONDecoder()
    rows = []
    for match in re.finditer(r'\{\s*"rank"\s*:', log):
        try:
            row, _ = decoder.raw_decode(log, match.start())
        except ValueError:
            continue
        if row.get("phase") == "prefill":
            rows.append(row)
    return rows


def summarize(rows, width):
    selected = sorted((row for row in rows if row["rows"] == width), key=lambda row: row["rank"])
    if [row["rank"] for row in selected] != list(range(16)):
        raise ValueError(f"Expected exactly one record per rank at {width} rows")
    if not all(
        (row["ep"], row["dp"], row["cp"]) == (16, 4, 4)
        and row["matched_expert_counts"]
        and 0 <= row["active"] <= width
        for row in selected
    ):
        raise ValueError("Unexpected process-group geometry, expert counts or active rows")
    by_arm = {}
    for arm in ("reference", "native"):
        by_arm[arm] = {}
        for clock in ("host", "stream"):
            result = [median(row[f"{arm}_{clock}_samples_ms"]) for row in selected]
            if not all(len(row[f"{arm}_{clock}_samples_ms"]) == 2 for row in selected):
                raise ValueError("Expected complete ABBA timing samples")
            by_arm[arm][clock] = {"rank_median_ms": median(result), "slowest_rank_ms": max(result)}
    native = by_arm["native"]["stream"]["rank_median_ms"]
    reference = by_arm["reference"]["stream"]["rank_median_ms"]
    return {
        "rows_per_rank": width, "ranks": len(selected), "minimum_active_rows": min(row["active"] for row in selected),
        "maximum_active_rows": max(row["active"] for row in selected),
        "expert_counts_exact": True,
        "maximum_absolute_difference": max(row[k] for row in selected
                                          for k in ("eager_max_abs", "eager_changed_inputs_max_abs")),
        "timings": by_arm, "stream_rank_median_speedup": reference / native,
        "scope": "Per-rank medians from two samples per arm. Ranks participate in the same EP operation and are not independent benchmark replicates.",
    }


def audit(log, terminal):
    raw = log.read_bytes()
    rows = parse_stdout(raw.decode(errors="replace"))
    if len(rows) != 32:
        raise ValueError("Expected 32 complete microbenchmark records")
    return {
        "scope": "EP16 W8A8 eager Prefill router, two synthetic input variants, per-call device stream and host results. Full-model quality and throughput remain to be measured.",
        "probe_exit": int(terminal.read_text()), "probe_stdout_sha256": sha256(raw).hexdigest(),
        "validation_tolerances": {"rtol": 0.045, "atol": 0.04},
        "shapes": [summarize(rows, size) for size in (512, 2048)],
    }, sorted(rows, key=lambda row: (row["rows"], row["rank"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("terminal", type=Path)
    parser.add_argument("--records", type=Path)
    args = parser.parse_args()
    report, records = audit(args.log, args.terminal)
    if args.records:
        args.records.write_text("".join(json.dumps(row) + "\n" for row in records))
    print(json.dumps(report, indent=2))
