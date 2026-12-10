"""Summarize logged Prefill work in the qualified cold 32K comparison windows."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


PROFILE = 32768
LOG = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP(\d+) EP\d+ PID\d+\] "
    r"Prefill batch, #new-seq: \d+, #new-token: (\d+), #cached-token: (\d+)"
)


def summarize(stage, total_dp):
    if (stage / "formal.exit").read_text().strip() != "0":
        raise ValueError("A qualified formal run is required")
    runtime = stage / "runtime"
    accepted, = (runtime / "results/sglang").glob("*/accepted_phases.json")
    raw = accepted.read_bytes()
    report = json.loads(raw)
    formal, = (p for p in report["phase_checks"] if p["input_tokens"] == PROFILE and p["phase"] == "formal")
    assert (formal["successful"], formal["output_tokens"], formal["max_concurrency"]) == (32, 1024, 16)
    assert formal["exact_actual_inputs_match_shared_dataset"] and not formal["steady_activity"]["observed_activity"]

    bounds = accepted.parent / "phase_boundaries.jsonl"
    events = [row for row in map(json.loads, bounds.read_text().splitlines())
              if row["phase"] == "formal" and row["input_tokens"] == PROFILE]
    before, after = events[-2:]
    assert (before["stage"], after["stage"]) == ("before_CLI", "after_CLI")
    start, end = before["wall_epoch_seconds"], after["wall_epoch_seconds"]
    leaders = defaultdict(list)
    for line in (runtime / "baseline/sglang/server.log").read_text(errors="replace").splitlines():
        match = LOG.match(line)
        if not match:
            continue
        timestamp, dp, rank, new_tokens, cached_tokens = match.groups()
        when = datetime.fromisoformat(timestamp).replace(tzinfo=timezone.utc).timestamp()
        if int(rank) % (16 // total_dp) == 0 and start <= when <= end:
            leaders[int(dp)].append((when - start, int(new_tokens), int(cached_tokens)))
    assert set(leaders) == set(range(total_dp))
    assert sum(tokens for rows in leaders.values() for _, tokens, _ in rows) == 32 * PROFILE
    return {
        "formal_receipt_sha256": sha256(raw).hexdigest(),
        "leaders": {key: {"batches": len(rows), "new_tokens": sum(x[1] for x in rows),
                          "cached_tokens": sum(x[2] for x in rows), "first_log_s": rows[0][0],
                          "last_log_s": rows[-1][0], "batch_shapes": dict(Counter(x[1] for x in rows))}
                    for key, rows in sorted(leaders.items())},
        "scope": "Second-resolution scheduler batch logs relative to formal CLI entry. "
                 "These timestamps do not identify device kernel duration.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tp4_dp4", type=Path)
    parser.add_argument("tp8_dp2", type=Path)
    args = parser.parse_args()
    print(json.dumps({"tp4_dp4": summarize(args.tp4_dp4, 4),
                      "tp8_dp2": summarize(args.tp8_dp2, 2)}, indent=2))
