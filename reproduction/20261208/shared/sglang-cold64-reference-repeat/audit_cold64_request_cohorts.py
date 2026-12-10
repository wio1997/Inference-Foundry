"""Compare cold-64K request cohorts and stream gaps by frozen input identity."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from os.path import commonprefix
from pathlib import Path
from runpy import run_path
from statistics import median


def read(stage, formal, load_times):
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    predictions = {}
    times, source = formal(accepted, load_times, 65536, predictions=predictions)
    assert times.keys() == predictions.keys() and len(times) == 32
    assert all(len(row) >= 3 and all(a <= b for a, b in zip(row, row[1:])) for row in times.values())
    assert all(isinstance(output, str) for output in predictions.values())
    return times, predictions, source, summarize_routes(stage, accepted)


def summarize_routes(stage, accepted):
    contract, = (row["SQLite_timestamp_contract"] for row in json.loads(accepted.read_bytes())["phase_checks"]
                 if row["phase"] == "formal" and row["input_tokens"] == 65536)
    first, last = contract["SQLite_first_request_wall"], contract["SQLite_last_request_wall"]
    raw = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
    routes = sorted((row for row in map(json.loads, raw.splitlines()) if first <= row["wall"] <= last),
                    key=lambda row: row["wall"])
    assert len(routes) == len({row["rid"] for row in routes}) == 32
    return {
        "log_sha256": sha256(raw).hexdigest(),
        "initial_s": routes[15]["wall"] - routes[0]["wall"],
        "last_route_since_first_submission_s": routes[-1]["wall"] - first,
        "initial_routes_by_dp": dict(sorted(Counter(row["selected"] for row in routes[:16]).items())),
        "all_routes_by_dp": dict(sorted(Counter(row["selected"] for row in routes).items())),
    }


def request_stats(row, origin):
    start, first, end = row[0], row[1], row[-1]
    gaps = [b - a for a, b in zip(row[1:], row[2:])]
    return {
        "submission_s": start - origin,
        "first_token_s": first - start,
        "after_first_s": end - first,
        "client_stream_intervals": len(gaps),
        "long_gap_s": sum(gap for gap in gaps if gap > 0.25),
    }


def compare(control, candidate):
    a, a_text, a_src, a_routes = control
    b, b_text, b_src, b_routes = candidate
    assert a.keys() == b.keys()
    first_wave = set(sorted(a, key=lambda key: a[key][0])[:16])
    assert first_wave == set(sorted(b, key=lambda key: b[key][0])[:16])
    a_origin = min(t[0] for t in a.values())
    b_origin = min(t[0] for t in b.values())
    matched = {
        key: (request_stats(a[key], a_origin), request_stats(b[key], b_origin))
        for key in a
    }

    def summarize(keys):
        return {
            "requests": len(keys),
            "equal_predictions": sum(a_text[k] == b_text[k] for k in keys),
            "median_common_prediction_prefix_characters": median(
                len(commonprefix((a_text[k], b_text[k]))) for k in keys
            ),
            "unchanged_stream_interval_counts": sum(
                matched[k][0]["client_stream_intervals"] == matched[k][1]["client_stream_intervals"]
                for k in keys
            ),
            "medians": {
                name: {
                    "control": median(matched[k][0][name] for k in keys),
                    "candidate": median(matched[k][1][name] for k in keys),
                    "paired_delta": median(matched[k][1][name] - matched[k][0][name] for k in keys),
                }
                for name in next(iter(matched.values()))[0]
            },
        }

    tail_key = max(b, key=lambda key: b[key][-1])
    tail_control, tail_candidate = matched[tail_key]
    return {
        "control_accepted_sha256": a_src,
        "candidate_accepted_sha256": b_src,
        "routing": {"control": a_routes, "candidate": b_routes},
        "initial": summarize(first_wave),
        "refill": summarize(set(a) - first_wave),
        "last_candidate_request": {
            "input_sha256": tail_key,
            "equal_prediction": a_text[tail_key] == b_text[tail_key],
            "common_prediction_prefix_characters": len(commonprefix((a_text[tail_key], b_text[tail_key]))),
            "control": tail_control,
            "candidate": tail_candidate,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "formal_reader", "timeline_reader"):
        parser.add_argument(field, type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    readers = (run_path(str(args.formal_reader))["formal"], run_path(str(args.timeline_reader))["load_times"])
    reference = read(args.control, *readers)
    print(json.dumps({
        "scope": "Same frozen inputs, SQLite time points and exact prediction comparison. "
                 "Client streaming intervals are distinct from model Verify rounds. "
                 "Long-gap sums can overlap across requests.",
        "comparisons": [compare(reference, read(stage, *readers)) for stage in args.candidates],
    }, indent=2))
