"""Find the client output spans that extend the scoped cold-64K tail."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def purely_streaming(rows):
    deltas = defaultdict(lambda: [0, 0])
    for submitted, first, last in rows.values():
        deltas[submitted][0] += 1
        deltas[first][0] -= 1
        deltas[first][1] += 1
        deltas[last][1] -= 1
    ordered = sorted(deltas)
    waiting = streaming = 0
    totals = Counter()
    for point, next_point in zip(ordered, ordered[1:]):
        waiting += deltas[point][0]
        streaming += deltas[point][1]
        assert waiting >= 0 and streaming >= 0
        if waiting == 0 and streaming > 0:
            totals[streaming] += next_point - point
    return dict(sorted(totals.items()))


def audit(global_receipt, scoped_receipt, score, tools, route_reader=None, assignment_reader=None):
    read_formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    measured = json.loads(score.read_bytes())["scoped_vs_global"]
    observed = []
    for source, arm in ((global_receipt, "control"), (scoped_receipt, "candidate")):
        streams, digest = read_formal(source, load_times, 65536)
        assert digest == measured[f"{arm}_accepted_sha256"]
        assert len(streams) == 32
        zero = min(row[0] for row in streams.values())
        endpoints = {key: (row[0] - zero, row[1] - zero, row[-1] - zero) for key, row in streams.items()}
        assert all(a <= b <= c for a, b, c in endpoints.values())
        wall = max(row[-1] for row in endpoints.values())
        assert abs(wall - measured["wall_seconds"][arm]) < 0.001
        pure = purely_streaming(endpoints)
        assert abs(sum(pure.values()) - measured["client_phases_seconds"][arm]["streaming_only"]) < 0.001
        observed.append((endpoints, pure, wall, digest))

    old, new = observed[0][0], observed[1][0]
    assert old.keys() == new.keys()
    first_wave = set(sorted(new, key=lambda key: new[key][0])[:16])
    assert first_wave == set(sorted(old, key=lambda key: old[key][0])[:16])
    deadline = 32 * 1024 / measured["metrics"]["thresholds"]["output_tps"]

    def span(row):
        return row[-1] - row[1]

    candidates = []
    restored_end = {}
    for key, row in new.items():
        end = row[1] + span(old[key])
        restored_end[key] = end
        if row[-1] > deadline:
            candidates.append({
                "input_sha256": key,
                "arrival_wave": "initial" if key in first_wave else "refill",
                "scoped_first_token_s": row[1], "scoped_end_s": row[-1],
                "global_end_s": old[key][-1],
                "scoped_after_first_s": span(row), "global_after_first_s": span(old[key]),
                "scoped_end_with_global_output_span_s": end,
                "scoped_post_first_excess_s": span(row) - span(old[key]),
            })
    candidates.sort(key=lambda row: row["scoped_end_s"], reverse=True)
    tail = max(new, key=lambda key: new[key][-1])
    last_with_one = max(restored_end[tail] if key == tail else row[-1] for key, row in new.items())
    out = {
        "target_wall_s": deadline,
        "score_sha256": sha256(score.read_bytes()).hexdigest(),
        "global": {"accepted_sha256": observed[0][3], "pure_streaming_wall_by_total_active": observed[0][1]},
        "scoped": {"accepted_sha256": observed[1][3], "pure_streaming_wall_by_total_active": observed[1][1]},
        "scoped_requests_finishing_after_target": candidates,
        "scoped_wall_if_only_last_request_uses_global_output_span_s": last_with_one,
        "scoped_wall_if_all_use_global_output_spans_s": max(restored_end.values()),
        "scope": "Exact request-matched client timestamps. Span substitutions hold admissions and first-token times fixed; they are not scheduler or operator predictions.",
    }
    if route_reader is not None:
        routing = run_path(str(route_reader))
        assign = run_path(str(assignment_reader))["feasible_pinned_routes"]
        source_score = json.loads(score.read_bytes())["scoped_vs_global_request_cohorts"]
        out["last_scoped_request_route_bounds"] = {}
        for source, name, original_name in (
            (global_receipt, "global", "control"), (scoped_receipt, "scoped", "candidate")
        ):
            expected = {
                "accepted_phases_sha256": out[name]["accepted_sha256"],
                "route_log_sha256": source_score["routing"][original_name]["log_sha256"],
            }
            stage = source.parents[4]
            records = routing["load"](stage, expected, read_formal, load_times, 65536)
            out["last_scoped_request_route_bounds"][name] = routing["bound"](records, tail, assign)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("global_receipt", "scoped_receipt", "score", "tools"):
        p.add_argument(name, type=Path)
    p.add_argument("--route-reader", type=Path)
    p.add_argument("--assignment-reader", type=Path)
    a = p.parse_args()
    if bool(a.route_reader) != bool(a.assignment_reader):
        p.error("Provide both route readers")
    print(json.dumps(audit(a.global_receipt, a.scoped_receipt, a.score, a.tools,
                           a.route_reader, a.assignment_reader), indent=2, allow_nan=False))
