"""Summarize qualified per-rank EP16 probe receipts."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


RANKS = set(range(16))
ROWS = (32, 20, 5)
ARMS = (("reference-packed", "packed", False),
        ("clamp10-packed", "packed", True),
        ("clamp10-per-expert", "per-expert", True))


def summarize(job):
    assert (job / "probe.exit").read_text().strip() == "0"
    result, bindings, widths = {}, set(), set()
    for name, layout, clamp in ARMS:
        ranks, sources = {}, {}
        for path in sorted((job / "results" / name).glob("rank-*.json")):
            raw = path.read_bytes()
            row = json.loads(raw)
            rank = row["rank"]
            assert rank not in ranks and path.name == f"rank-{rank:02}.json"
            assert row["weight_layout"] == layout and row["clamp10"] is clamp
            assert tuple(case["rows"] for case in row["cases"]) == ROWS
            widths.update(case["route_width"] for case in row["cases"])
            bindings.add(row["binding_sha256"])
            ranks[rank] = {case["rows"]: case for case in row["cases"]}
            sources[path.name] = sha256(raw).hexdigest()
        assert set(ranks) == RANKS
        cases = []
        for size in ROWS:
            rows = [ranks[rank][size] for rank in sorted(ranks)]
            assert [row["active"] for row in rows] == [size-1 if rank % 4 != 3 else 0 for rank in range(16)]
            elapsed = [row["median_device_stream_ms"] for row in rows]
            assert all(isfinite(value) and value > 0 for value in elapsed)
            cases.append({"rows": size, "total_active_rows": sum(row["active"] for row in rows),
                          "max_absolute_error": max(row["max_active_absolute_error"] for row in rows),
                          "median_of_rank_stream_medians_ms": median(elapsed),
                          "max_rank_stream_median_ms": max(elapsed)})
        result[name] = {"cases": cases, "rank_receipt_sha256": sources}
    binding, = bindings
    width, = widths
    return {"scope": "One synthetic EP16 device suite. Rank timing summaries do not establish serving TPS.",
            "binding_sha256": binding, "route_width": width, "arms": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.job.resolve(strict=True)), indent=2))
