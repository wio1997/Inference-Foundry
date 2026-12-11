"""Measure shared client gaps before and after first refill for a matched pair."""

import argparse
import json
from pathlib import Path
from runpy import run_path
from statistics import quantiles


def summarize_spans(spans):
    largest = max(spans, default=0)
    return {
        "count": len(spans),
        "wall_s": sum(spans),
        "p95_s": quantiles(spans, n=100, method="inclusive")[94] if len(spans) > 1 else largest,
        "max_s": largest,
        "count_gt_250ms": sum(duration > 0.25 for duration in spans),
        "excess_over_250ms_s": sum(max(duration - 0.25, 0) for duration in spans),
    }


def audit_pair(job, original, tools, replay):
    candidate = Path((job / "candidate.path").read_text().strip())
    proof = json.loads((job / "formal-audit.json").read_bytes())["against_selected"]
    accepted = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))["accepted"]
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    mixed_gaps = run_path(str(replay))["mixed_gaps"]
    arms, keys = {}, {}
    for label, stage in (("control", original), ("candidate", candidate)):
        records, digest = formal(accepted(stage), load_times, 65536)
        assert digest == proof[f"{label}_accepted_sha256"] and len(records) == 32
        ordered = sorted(records, key=lambda key: records[key][0])
        keys[label] = set(ordered[:16]), set(ordered[16:])
        origin, cut = records[ordered[0]][0], records[ordered[16]][0]
        complete = min(records[key][-1] for key in ordered[:16])
        gaps = mixed_gaps(records.values())
        overall = [end - start for _, end, start in gaps]
        early = [min(end, cut) - start for _, end, start in gaps if start < cut]
        refill = [end - max(start, cut) for _, end, start in gaps if end > cut]
        assert abs(sum(overall) - sum(early) - sum(refill)) < 1e-7
        assert sum(overall) <= proof["client_phases_seconds"][label]["mixed"] + 0.001
        arms[label] = {
            "accepted_sha256": digest,
            "first_refill_s": cut - origin,
            "initial_requests_first_completion_s": complete - origin,
            "all": summarize_spans(overall),
            "before_first_refill": summarize_spans(early),
            "after_first_refill": summarize_spans(refill),
        }
    assert keys["control"] == keys["candidate"]
    return {
        "scope": "Merged client no-frame intervals during concurrent waiting and streaming, split at first refill submission.",
        "matching_initial_inputs": 16,
        "matching_refill_inputs": 16,
        **arms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "original", "tools", "replay"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_pair(args.job, args.original, args.tools, args.replay), indent=2, allow_nan=False))
