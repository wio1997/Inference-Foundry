"""Recount host result waits by intervening scheduler submissions in an approved RID capture."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def summarize(path, expected):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines()]
    status, = (row for row in rows if row["phase"] == "capture.status")
    rank = status["rank"]
    if digest != expected[rank]:
        raise ValueError("This rank does not bind to the linked host audit")
    waits = {row["step"]: row for row in rows if row["phase"] == "scheduler.result_wait"}
    launches = sorted((row for row in rows if row["phase"] == "scheduler.run_batch"),
                      key=lambda row: row["step"])
    groups = defaultdict(list)
    for prev, nxt in zip(launches, launches[1:]):
        if prev["mode"] != "decode" or nxt["mode"] != "decode":
            continue
        wait = waits[prev["step"]]
        if wait["scheduler_step"] != prev["scheduler_step"] or wait["start_ns"] != prev["end_ns"]:
            raise ValueError("The result wait does not begin at the linked launch return")
        skipped = nxt["scheduler_step"] - prev["scheduler_step"] - 1
        if skipped < 0:
            raise ValueError("The native step index did not advance")
        groups[skipped].append((wait["end_ns"] - wait["start_ns"]) / 1e6)
    return {"rank": rank, "dp_rank": status["dp_rank"], "linked_steps": status["linked_results"],
            "sha256": digest, "decode_wait_by_intervening_native_launches": {
                k: {"count": len(v), "p50_ms": median(v), "min_ms": min(v), "max_ms": max(v)}
                for k,v in sorted(groups.items())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interval_audit", type=Path)
    parser.add_argument("trace_files", type=Path, nargs="+")
    args = parser.parse_args()
    audit = json.loads(args.interval_audit.read_bytes())
    qualified = {row["ranks"]["rank"]: row["trace_sha256"]
                 for row in audit["traced_processes"] if row["full_host_capture"]}
    results = [summarize(path, qualified) for path in args.trace_files]
    if sorted(row["rank"] for row in results) != sorted(qualified):
        raise ValueError("Missing qualified scheduler rank")
    print(json.dumps(results, indent=2))
