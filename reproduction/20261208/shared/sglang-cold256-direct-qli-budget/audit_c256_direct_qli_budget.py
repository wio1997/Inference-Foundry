"""Summarize the recorded same-stream intervals for mode-3 QLI."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


PHASES = ("query_and_weights", "native_indexer", "finalize_local", "gather_indices", "full_valid_lengths")
LEADERS = (0, 4, 8, 12)


def audit(stage):
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    source = accepted.read_bytes()
    document = json.loads(source)
    rows = {q["phase"]: q for q in document["phase_checks"]}
    assert set(rows) == {"warmup", "formal"}
    for name, count in (("warmup", 16), ("formal", 32)):
        row = rows[name]
        assert (row["input_tokens"], row["output_tokens"], row["max_concurrency"], row["successful"]) == (
            262144, 1024, 16, count
        )
        assert row["exact_actual_inputs_match_shared_dataset"]
        assert not row["steady_activity"]["observed_activity"]
    window = rows["formal"]["SQLite_timestamp_contract"]
    assert window["SQLite_contained_by_CLI_wall"]
    first, last = window["SQLite_first_request_wall"], window["SQLite_last_request_wall"]
    sources = {}
    groups = defaultdict(list)
    sample_counts = {}
    for rank in LEADERS:
        path = stage / "runtime/qli-mode3-budget" / f"mode3-rank-{rank}.jsonl"
        if not path.exists():
            sample_counts[rank] = 0
            continue
        raw = path.read_bytes()
        sources[rank] = sha256(raw).hexdigest()
        selected = [row for row in map(json.loads, raw.splitlines())
                    if first <= row["wall_ns"] / 1e9 <= last]
        for row in selected:
            assert (row["mode"], row["rank"], row["local_rows"], row["all_rows"]) == (3, rank, 2048, 8192)
            assert row["ratio"] in (1, 2) and all(math.isfinite(row[k]) and row[k] >= 0 for k in PHASES)
            key = (row["ratio"], row["global_end"] // 32768, row["has_lengths"])
            groups[key].append(row)
        sample_counts[rank] = len(selected)
    assert groups, "No completed mode-3 samples in the formal window"
    summary = [
        {"ratio": ratio, "global_end_bucket_start": bucket * 32768, "has_lengths": lengths,
         "ranks": sorted({row["rank"] for row in samples}), "samples": len(samples),
         "median_ms": {key: median(row[key] for row in samples) for key in PHASES}}
        for (ratio, bucket, lengths), samples in sorted(groups.items())
    ]
    return {
        "scope": "Sampled dependency intervals on the originating NPU stream. "
                 "The gather interval includes observed stream dependencies. No summation across ranks.",
        "accepted_sha256": sha256(source).hexdigest(), "rank_sha256": sources,
        "formal_samples_by_rank": sample_counts, "formal_stage_timings": summary,
        "formal_score_diagnostic": document["formal_metrics"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    print(json.dumps(audit(parser.parse_args().stage), indent=2))
