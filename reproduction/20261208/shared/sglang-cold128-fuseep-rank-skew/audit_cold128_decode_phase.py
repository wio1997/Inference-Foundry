"""Group periodic Decode reports by intervals wholly inside one measured client phase."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


REPORT = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?:\.\d+)? DP(\d+) TP(\d+) EP\d+ PID\d+\] "
    r"Decode batch, #running-req: (\d+), .*?accept len: ([\d.]+), accept rate: ([\d.]+), "
    r"npu graph: (True|False), gen throughput \(token/s\): ([\d.]+),"
)


def client_segments(intervals):
    rows = [(p["start"], p["first_token"], p["end"]) for p in intervals]
    assert len(rows) == 32
    endpoints = sorted({v for row in rows for v in row})
    segments = []
    for a, b in zip(endpoints, endpoints[1:]):
        waiting = any(start <= a < first for start, first, _ in rows)
        streaming = any(first <= a < end for _, first, end in rows)
        mode = "mixed" if waiting and streaming else "streaming_only" if streaming else "other"
        if segments and segments[-1][2] == mode:
            segments[-1] = segments[-1][0], b, mode
        else:
            segments.append((a, b, mode))
    return segments


def classify(stage, receipt, input_tokens=131072):
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    raw = accepted.read_bytes()
    item, = (p for p in json.loads(raw)["phase_checks"]
             if p["input_tokens"] == input_tokens and p["phase"] == "formal")
    clock = item["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    baseline_wall = clock["SQLite_first_request_wall"]
    export, = (row for row in json.loads(receipt.read_bytes())["phases"] if row["phase"] == "formal")
    segments = client_segments(export["timestamps_s"])
    begins = [seg[0] for seg in segments]
    raw_log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    last_report = {}
    matches = defaultdict(list)
    for line in raw_log.decode(errors="replace").splitlines():
        match = REPORT.match(line)
        if not match:
            continue
        stamp, dp, tp, running, length, rate, graph, tps = match.groups()
        dp = int(dp)
        if int(tp) != 4 * dp:
            continue
        moment = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp() - baseline_wall
        previous = last_report.get(dp)
        last_report[dp] = moment
        if previous is None or previous >= moment:
            continue
        where = bisect_right(begins, previous) - 1
        if where < 0:
            continue
        begin, end, mode = segments[where]
        if mode == "other" or not begin <= previous <= moment + 1 <= end:
            continue
        matches[mode, int(running)].append((float(length), float(rate), graph == "True", float(tps), moment - previous))
    summary = []
    for (phase, live), data in sorted(matches.items()):
        summary.append({"phase": phase, "running_on_dp_at_report": live, "reports": len(data),
                        "accept_length_median": median(v[0] for v in data),
                        "accept_rate_median": median(v[1] for v in data),
                        "npu_graph_reports": sum(v[2] for v in data),
                        "local_reported_output_tps_median": median(v[3] for v in data),
                        "elapsed_between_reports_s_median": median(v[4] for v in data)})
    if not summary:
        raise ValueError("No complete report intervals inside a measured client phase")
    return {"accepted_phases_sha256": sha256(raw).hexdigest(),
            "sqlite_receipt_sha256": sha256(receipt.read_bytes()).hexdigest(),
            "server_log_sha256": sha256(raw_log).hexdigest(), "summary": summary}


def audit(wide_job, small_job):
    instances = {"control": (wide_job, "control"), "wide": (wide_job, "candidate"),
                 "limited": (small_job, "candidate")}
    output = {}
    for key, (run, label) in instances.items():
        root = Path((run / f"{label}.path").read_text().strip()).resolve(strict=True)
        output[key] = classify(root, run / f"{label}-qualified-sqlite.json")
    return {"scope": "Consecutive per-DP leader reports whose whole coarse timestamp interval fits a client phase. Batch size is at report time. Report values are samples, not counted tokens or device throughput.",
            "arms": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wide_job", type=Path)
    parser.add_argument("small_job", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.wide_job, args.small_job), indent=2, allow_nan=False))
