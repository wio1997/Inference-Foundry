"""Locate real, sampled two-wave dispatches in the candidate's client timeline."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from audit_c256_two_waves_pair import HITS


def load_case(stage, reader, expected, input_tokens=262144):
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    data = accepted.read_bytes()
    assert sha256(data).hexdigest() == expected
    phase, = (row for row in json.loads(data)["phase_checks"] if row["phase"] == "formal")
    assert not phase["steady_activity"]["observed_activity"] and phase["exact_actual_inputs_match_shared_dataset"]
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    root = accepted.parent
    anchor = json.loads((root / "clock_anchor.json").read_bytes())
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    timeline = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    rows, _ = reader(accepted, timeline, input_tokens)
    assert len(rows) == 32
    first, last = min(t[0] for t in rows.values()), max(t[-1] for t in rows.values())
    assert abs(first + offset - clock["SQLite_first_request_wall"]) < .001
    assert abs(last + offset - clock["SQLite_last_request_wall"]) < .001
    return rows, offset, clock


def activity(rows, stamp):
    waiting = sum(row[0] <= stamp < row[1] for row in rows.values())
    streaming = sum(row[1] <= stamp < row[-1] for row in rows.values())
    return waiting, streaming


def stream_profile(rows, key):
    raw = rows[key]
    long_gaps = [right - left for left, right in zip(raw[1:], raw[2:]) if right - left > .25]
    return {"ttft_s": raw[1] - raw[0], "post_first_s": raw[-1] - raw[1],
            "gap_count_over_250ms": len(long_gaps), "gap_s_over_250ms": sum(long_gaps),
            "longest_gap_s": max(long_gaps, default=0)}


def audit(candidate, historical, tools, candidate_sha, historical_sha, input_tokens=262144):
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    current, offset, clock = load_case(candidate, reader, candidate_sha, input_tokens)
    old, _, _ = load_case(historical, reader, historical_sha, input_tokens)
    assert current.keys() == old.keys()
    initial = set(sorted(current, key=lambda key: current[key][0])[:16])
    assert initial == set(sorted(old, key=lambda key: old[key][0])[:16])
    slowest = sorted(current, key=lambda key: current[key][-1] - current[key][1], reverse=True)[:2]
    log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
    first_wall = clock["SQLite_first_request_wall"]
    last_wall = clock["SQLite_last_request_wall"]
    groups = defaultdict(dict)
    for rank, sample, rows, epoch in HITS.findall(log):
        stamp = int(epoch) / 1e9
        if not first_wall <= stamp <= last_wall:
            continue
        rank, counter = int(rank), int(sample)
        assert rank not in groups[counter]
        groups[counter][rank] = int(rows), stamp
    summary = Counter()
    retained = []
    first = min(row[0] for row in current.values())
    for number, values in sorted(groups.items()):
        if values.keys() != set(range(16)):
            continue
        assert {rows for rows, _ in values.values()} == {2048}
        times = [stamp - offset for _, stamp in values.values()]
        left, right = min(times), max(times)
        mid = (left + right) / 2
        waiting, streaming = activity(current, mid)
        window = "mixed" if waiting and streaming else "waiting_only" if waiting else "streaming_only" if streaming else "idle"
        summary[window] += 1
        overlap = sum(current[key][1] <= mid < current[key][-1] for key in slowest)
        retained.append({"sample": number, "from_first_submit_s": mid - first, "local_paired_rank_spread_ms": (right - left) * 1000,
                         "waiting": waiting, "streaming": streaming, "slowest_two_streaming": overlap})
    assert retained
    return {
        "scope": "Stable candidate SQLite clock and bounded marker samples, not all steps. The historical run is independent and is used only to compare the same request spans.",
        "candidate_accepted_sha256": candidate_sha, "historical_accepted_sha256": historical_sha,
        "sampled_steps_by_client_activity": dict(summary), "two_wave_samples": retained,
        "candidate_slowest_two": [
            {"input_sha256": key, "initial_wave": key in initial, "candidate": stream_profile(current, key),
             "historical": stream_profile(old, key)} for key in slowest
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "historical", "tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("candidate_sha")
    parser.add_argument("historical_sha")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
