"""Bound dispatch for the last FP32 formal request using all 32 client windows."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


BATCH = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) .*?\] (Prefill|Decode) batch, (.*)$")
PREFILL_FIELDS = re.compile(r"#(new-token|running-req|queue-req|new-seq): (\d+)")


def admitted_batches(server_log, dp, start, end):
    rows = Counter()
    sizes = Counter()
    fields = {}
    for line in server_log.read_text().splitlines():
        match = BATCH.match(line)
        if not match or int(match[2]) != dp:
            continue
        wall = datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        if wall < start or wall + 1 > end:
            continue
        rows[match[3]] += 1
        if match[3] == "Prefill":
            for name, value in PREFILL_FIELDS.findall(match[4]):
                fields.setdefault(name, []).append(int(value))
                if name == "new-token":
                    sizes[int(value)] += 1
    return {
        "scoped_to_complete_logged_seconds": True,
        "batch_reports_by_mode": rows,
        "prefill_token_size_counts": sizes,
        "prefill_field_ranges": {name: [min(values), max(values)] for name, values in fields.items()},
    }


def audit(job, selected, tools, assignment_source):
    candidate = Path((job / "candidate.path").read_text().strip())
    cohorts = json.loads((job / "cohort-audit.json").read_bytes())["against_current_selected"]
    read = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    accepted = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))["accepted"]
    assign = run_path(str(assignment_source))["feasible_pinned_routes"]
    target = cohorts["last_candidate_request"]["input_sha256"]
    evidence = {"target_input_sha256": target, "runs": {}}
    for role, stage in (("control", selected), ("candidate", candidate)):
        acceptance = accepted(stage)
        streams, pin = read(acceptance, load, 65536)
        assert pin == cohorts[f"{role}_accepted_sha256"]
        clock, = (row["SQLite_timestamp_contract"] for row in json.loads(acceptance.read_bytes())["phase_checks"]
                  if row["input_tokens"] == 65536 and row["phase"] == "formal")
        first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
        origin = min(stream[0] for stream in streams.values())
        tail = max(stream[-1] for stream in streams.values())
        assert clock["SQLite_contained_by_CLI_wall"] and abs((tail-origin) - (last-first)) < .001
        windows = {key: (row[0]-origin, row[1]-origin) for key, row in streams.items()}
        raw = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
        route_log = sha256(raw).hexdigest()
        assert route_log == cohorts["routing"][role]["log_sha256"]
        routes = sorted((r for r in map(json.loads, raw.splitlines()) if first <= r["wall"] <= last),
                        key=lambda r: r["wall"])
        assert len(routes) == len({r["rid"] for r in routes}) == len(windows) == 32
        times = [r["wall"]-first for r in routes]
        submit, token = windows[target]
        trials = []
        for allowance in (0.01, 0.10, 0.25, 1.0):
            edges = {key: [i for i,t in enumerate(times) if a-allowance <= t <= b+allowance]
                     for key,(a,b) in windows.items()}
            possible = assign(edges, target)
            trials.append({
                "allowance_s": allowance,
                "ordinal_choices": [i+1 for i in possible],
                "possible_dp": sorted({routes[i]["selected"] for i in possible}),
                "submit_to_route_bounds_s": [times[possible[0]]-submit, times[possible[-1]]-submit] if possible else None,
                "route_to_first_token_bounds_s": [token-times[possible[-1]], token-times[possible[0]]] if possible else None,
            })
        evidence["runs"][role] = {"accepted_sha256": pin, "route_log_sha256": route_log,
                                  "ttft_s": token-submit, "clock_aligned_bounds": trials}
        widest = trials[-1]
        if len(widest["ordinal_choices"]) == 1:
            entry = routes[widest["ordinal_choices"][0] - 1]
            server_log = stage / "runtime/baseline/sglang/server.log"
            evidence["runs"][role]["post_route_scheduler_reports"] = {
                "server_log_sha256": sha256(server_log.read_bytes()).hexdigest(),
                "selected_dp": entry["selected"],
                **admitted_batches(server_log, entry["selected"], entry["wall"],
                                   first + token - widest["allowance_s"]),
            }
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "selected", "tools", "assignment_source"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.job, args.selected, args.tools, args.assignment_source),
                     indent=2, allow_nan=False))
