"""Summarize the sampled C1 native-score and page-preparation intervals."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


LEADERS = (0, 4, 8, 12)
MODE = re.compile(rb"G46_QLI_QUERY_ROWS_MODE tp_rank=(\d+) mode=(\d+) rows=(\d+) local=(\d+)")


def audit(stage):
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    source = accepted.read_bytes()
    data = json.loads(source)
    formal, = (v for v in data["phase_checks"] if v["phase"] == "formal")
    assert (formal["input_tokens"], formal["output_tokens"], formal["successful"], formal["max_concurrency"]) == (
        262144, 1024, 32, 16
    )
    assert formal["exact_actual_inputs_match_shared_dataset"]
    clock = formal["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
    sources = {}
    per_rank = {}
    for rank in LEADERS:
        path = stage / "runtime/qli-runtime-budget" / f"guard-rank-{rank}.jsonl"
        if not path.exists():
            per_rank[rank] = []
            continue
        raw = path.read_bytes()
        sources[str(rank)] = sha256(raw).hexdigest()
        recorded = [row for row in map(json.loads, raw.splitlines())
                    if first <= row["wall_ns"] / 1e9 <= last]
        groups = defaultdict(list)
        for row in recorded:
            groups[(row["causal_end"] // 16384, row["reused"])].append(row)
        summaries = []
        for (prefix_bin, reused), rows in sorted(groups.items()):
            sampled = [row for row in rows if "stream_native_score_ms" in row]
            summaries.append({
                "causal_end_interval_start": prefix_bin * 16384,
                "reused": reused, "calls": len(rows),
                "query_rows": sorted({row["rows"] for row in rows}),
                "dense_fallback_rows": sum(row["dense_rows"] for row in rows),
                "sample_count": len(sampled),
                "median_materialize_ms": median(r["stream_materialize_ms"] for r in sampled) if sampled else None,
                "median_native_score_ms": median(r["stream_native_score_ms"] for r in sampled) if sampled else None,
            })
        per_rank[rank] = summaries
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    modes = Counter((int(rank), int(mode), int(rows), int(local))
                    for rank, mode, rows, local in MODE.findall(log))
    assert modes, "No native partitioned QLI mode marker was available"
    mode_summary = [
        dict(rank=rank, mode=mode, rows=rows, local_rows=local, logged_markers=count)
        for (rank, mode, rows, local), count in sorted(modes.items())
    ]
    return {
        "scope": "Sampled same-stream intervals on four TP leaders. Durations include "
                 "any stream gaps and do not add across ranks. Diagnostic score only.",
        "accepted_sha256": sha256(source).hexdigest(), "rank_receipt_sha256": sources,
        "logged_partitioned_modes_across_run": mode_summary,
        "formal_observed_eligible_reuse_calls": sum(
            row["calls"] for rows in per_rank.values() for row in rows
        ),
        "formal_cache_and_score_groups": per_rank,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    print(json.dumps(audit(parser.parse_args().stage), indent=2))
