"""Compare periodic Decode reports within matched cold-64K client phases."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def collect(stage, tools, classifier, expected_sha=None):
    assert (stage / "formal.exit").read_text().strip() == "0"
    accepted = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))["accepted"](stage)
    receipt = json.loads(accepted.read_bytes())
    formal, = (check for check in receipt["phase_checks"] if check["phase"] == "formal")
    assert (formal["input_tokens"], formal["output_tokens"], formal["successful"], formal["max_concurrency"]) == (65536, 1024, 32, 16)
    clock = formal["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    wall_start = clock["SQLite_first_request_wall"]
    read = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    streams, digest = read(accepted, load_times, 65536)
    if expected_sha is not None:
        assert digest == expected_sha
    origin = min(row[0] for row in streams.values())
    intervals = [{"start": values[0] - origin, "first_token": values[1] - origin, "end": values[-1] - origin}
                 for values in streams.values()]
    starts = sorted(row["start"] for row in intervals)
    refill = starts[16]
    base = classifier["client_segments"](intervals)
    # Split at the observed refill, preserving the comparator's whole-interval rule.
    slices = [(start, min(end, refill), "before_refill", mode) for start, end, mode in base if start < refill]
    slices += [(max(start, refill), end, "after_refill", mode) for start, end, mode in base if end > refill]
    begins = [row[0] for row in slices]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    reports = defaultdict(list)
    previous_by_dp = {}
    for line in log.decode(errors="replace").splitlines():
        match = classifier["REPORT"].match(line)
        if not match:
            continue
        stamp, dp, tp, running, length, acceptance, graph, rate = match.groups()
        dp, tp, running = map(int, (dp, tp, running))
        if tp != 4 * dp:
            continue
        now = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp() - wall_start
        previous = previous_by_dp.get(dp)
        previous_by_dp[dp] = now
        if previous is None or previous >= now:
            continue
        position = bisect_right(begins, previous) - 1
        if position < 0:
            continue
        start, end, part, mode = slices[position]
        if mode == "other" or not start <= previous <= now + 1 <= end:
            continue
        sample = (float(length), float(acceptance), float(rate), now - previous, int(graph == "True"))
        reports[part, mode, running, dp].append(sample)
        reports[part, mode, running, -1].append(sample)

    summary = []
    for (part, mode, running, dp), rows in sorted(reports.items()):
        length, acceptance, rate, period, graph = zip(*rows)
        summary.append({"part": part, "client_phase": mode, "running_at_report": running,
                        "dp": None if dp < 0 else dp, "samples": len(rows), "accept_length_median": median(length),
                        "acceptance_rate_median": median(acceptance), "reported_output_tps_median": median(rate),
                        "report_spacing_s_median": median(period), "graph_samples": sum(graph)})
    assert summary
    return {"accepted_sha256": digest, "server_log_sha256": sha256(log).hexdigest(),
            "first_refill_s": refill, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("control", "candidate", "tools", "classifier"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--control-sha")
    parser.add_argument("--candidate-sha")
    args = parser.parse_args()
    classifier = run_path(str(args.classifier))
    print(json.dumps({"scope": "Periodic DP-leader reports from whole log seconds inside a client phase. "
                      "Batch size is the logged instantaneous count. Neither decode rounds nor device time are inferred.",
                      "control": collect(args.control, args.tools, classifier, args.control_sha),
                      "candidate": collect(args.candidate, args.tools, classifier, args.candidate_sha)},
                     indent=2, allow_nan=False))
