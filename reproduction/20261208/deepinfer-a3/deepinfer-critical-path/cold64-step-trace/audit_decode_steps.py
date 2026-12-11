"""Compare DeepInfer device work and accepted drafts in real graph buckets."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


LEADERS = {0, 4, 8, 12}
TIMERS = ("target_forward", "sample_total", "verification", "draft_forward")


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def summarize(rows):
    requests = [request for row in rows for request in row["requests"]]
    proposed = sum(request["proposed"] for request in requests)
    accepted = sum(request["accepted"] for request in requests)
    return {"samples": len(rows), "dp_leaders": sorted({row["rank"] for row in rows}),
            "device_ms_medians": {name: median(row["device_ms"][name] for row in rows) for name in TIMERS},
            "sampled_request_rounds": len(requests), "proposed": proposed, "accepted": accepted,
            "acceptance_rate": accepted / proposed if proposed else None}


def matched_acceptance(groups):
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for (active, target, draft, phase), rows in groups.items():
        if phase not in ("mixed_refill", "final_decode"):
            continue
        for row in rows:
            for request in row["requests"]:
                key = (active, target, draft, row["rank"], request["request_id_sha256"])
                eligible = counts[key][phase]
                eligible[0] += 1
                eligible[1] += request["accepted"]
                eligible[2] += request["proposed"]
    result = []
    for minimum in (1, 2, 3):
        buckets = defaultdict(list)
        for key, phases in counts.items():
            a, b = phases["mixed_refill"], phases["final_decode"]
            if min(a[0], b[0]) >= minimum:
                buckets[key[:3]].append((a, b))
        for (active, target, draft), pairs in sorted(buckets.items()):
            difference = [100 * (b[1] / b[2] - a[1] / a[2]) for a, b in pairs]
            result.append({"minimum_sampled_rounds_per_request_per_phase": minimum, "local_requests": active,
                           "target_graph_rows": target, "draft_graph_seqs": draft, "matched_requests": len(pairs),
                           "mixed_refill_accepted_proposed": [sum(a[i] for a, _ in pairs) for i in (1, 2)],
                           "final_decode_accepted_proposed": [sum(b[i] for _, b in pairs) for i in (1, 2)],
                           "median_paired_acceptance_change_percentage_points": median(difference),
                           "requests_with_higher_or_lower_or_equal_tail_acceptance": [sum(x > 0 for x in difference),
                                                                                      sum(x < 0 for x in difference),
                                                                                      sum(x == 0 for x in difference)]})
    return result


def audit(run, sqlite, counters):
    validation, formal_sha = load(run / "aisbench/formal_65536_validated.json")
    independent, sqlite_sha = load(sqlite)
    progress, counters_sha = load(counters)
    formal, = (x for x in independent["phases"] if x["phase"] == "formal" and x["input_tokens"] == 65536)
    if (formal["accepted_request_receipt_sha256"] != formal_sha or progress["formal_validation_sha256"] != formal_sha
            or validation["detail_sha256"] not in formal["source_sha256"].values()):
        raise ValueError("Expected the independent SQLite and acceptance counts for this formal run")
    request_ids = {(row["rank"], row["request_id_sha256"]) for row in progress["requests"]}
    if len(request_ids) != 32:
        raise ValueError("Expected 32 complete formal request counters")
    refs = formal["timestamps_s"]
    zero = min(row["start"] for row in refs)
    refill = sorted(row["start"] for row in refs)[16] - zero
    last_first = max(row["first_token"] for row in refs) - zero
    end = max(row["end"] for row in refs) - zero
    timing = validation["timing"]
    start = timing["SQLite_first_request_wall"]
    if abs(timing["SQLite_last_request_wall"] - start - end) >= 0.001:
        raise ValueError("Formal validation and SQLite time bases disagree")

    groups = defaultdict(list)
    exclusions = defaultdict(int)
    sources = {}
    for path in sorted((run / "decode-step-trace").glob("decode-step-rank*.jsonl")):
        raw = path.read_bytes()
        sources[path.name] = sha256(raw).hexdigest()
        for line in raw.splitlines():
            row = json.loads(line)
            offset = row["wall_epoch_ns"] / 1e9 - start
            if not 0.02 < offset < end - 0.02:
                continue
            if row["rank"] not in LEADERS:
                raise ValueError("Unexpected driver rank")
            if (row["draft_graph_seqs"] is None or row["target_graph_rows"] <= 0 or not row["requests"]
                    or set(row["device_ms"]) != set(TIMERS)):
                exclusions["no_complete_graph_sample"] += 1
                continue
            durations = row["device_ms"]
            if not all(isfinite(ms) and ms > 0 for ms in durations.values()):
                raise ValueError("Unexpected device timer duration")
            if durations["verification"] + durations["draft_forward"] > durations["sample_total"] + 0.05:
                raise ValueError("Nested same-stream intervals exceed the enclosing sample")
            if any((row["rank"], x["request_id_sha256"]) not in request_ids for x in row["requests"]):
                exclusions["request_outside_formal_set"] += 1
                continue
            phase = "first_wave" if offset < refill else "mixed_refill" if offset < last_first else "final_decode"
            key = row["active_requests"], row["target_graph_rows"], row["draft_graph_seqs"], phase
            groups[key].append(row)

    if not groups or not any(key[-1] == "final_decode" for key in groups):
        raise ValueError("No complete device and request samples in the final Decode phase")
    return {"scope": "One instrumented cold-64K run. Worker output time determines the phase. "
                     "Verification and draft events are within sample_total. Events can overlap work on other ranks. "
                     "Only requests counted by the same step contribute to each bucket's draft acceptance.",
            "source_sha256": {"formal": formal_sha, "independent_sqlite": sqlite_sha, "complete_requests": counters_sha,
                              "device_steps": sources}, "phase_seconds": {"refill": refill, "last_first": last_first,
                                                                          "end": end},
            "excluded_formal_samples": dict(exclusions), "matched_acceptance": matched_acceptance(groups),
            "buckets": [{"local_requests": n, "target_graph_rows": target, "draft_graph_seqs": draft, "phase": phase,
                         **summarize(rows)} for (n, target, draft, phase), rows in sorted(groups.items())]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "sqlite", "counters"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--cohorts-only", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, args.sqlite, args.counters)
    if args.cohorts_only:
        result = {"scope": "Same DP and request, real target and draft graph buckets, earlier mixed-refill and "
                           "later final-Decode samples. The generated positions can differ.",
                  **{key: result[key] for key in ("source_sha256", "matched_acceptance")}}
    print(json.dumps(result, indent=2, allow_nan=False))
