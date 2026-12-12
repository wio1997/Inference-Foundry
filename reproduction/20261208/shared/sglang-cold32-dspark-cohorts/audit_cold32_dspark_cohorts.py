"""Identify how accept length and step cadence differ across real cold 32K requests."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import mean, median


BIND = re.compile(rb"TASK18_C32_DSPARK_RID rid_sha=([a-f0-9]{64}) input_sha=([a-f0-9]{64}) epoch_ns=(\d+)")


def request_bindings(log, wanted, first, last):
    result = {}
    for req, sample, epoch in BIND.findall(log):
        rid, sample = req.decode(), sample.decode()
        if sample in wanted and first <= int(epoch) / 1e9 <= last:
            if sample in result and result[sample] != rid:
                raise ValueError("Multiple server request IDs describe a formal input")
            result[sample] = rid
    assert result.keys() == wanted and len(set(result.values())) == len(wanted)
    return result


def group(rows):
    values = {}
    for key in ("client_tpot_ms", "verify_rounds", "mean_committed_tokens_per_verify", "mean_correct_drafts_per_verify",
                "median_recorded_step_cpu_ms"):
        values[key] = median(r[key] for r in rows)
    return values


def audit(stage, tools):
    read = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    streams, digest = read(accepted, timeline, 32768)
    formal, = (p for p in json.loads(accepted.read_bytes())["phase_checks"] if p["phase"] == "formal")
    clock = formal["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    pairs = request_bindings(log, set(streams), clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])
    raw_state = (stage / "dspark-state.json").read_bytes()
    state = json.loads(raw_state)
    assert state["dp_recorders"] == 4
    requests = defaultdict(dict)
    for row in state["native_rows"]:
        req = row["rid_sha256"]
        report = requests[req]
        key = (row["dp"], row["forward_ct"])
        assert key not in report
        report[key] = row

    rows = []
    for sample, rid in pairs.items():
        timings = streams[sample]
        verify = list(requests[rid].values())
        observed_steps = [row["step_cpu_ms"] for row in verify if row["step_cpu_ms"] is not None]
        assert verify and observed_steps
        assert all(row["acc_len"] >= 0 and row["correct_drafts"] >= 0 for row in verify)
        rows.append({"input_sha256": sample, "verify_rounds": len(verify),
                     "client_tpot_ms": (timings[-1] - timings[1]) * 1000 / 1023,
                     "mean_committed_tokens_per_verify": mean(r["acc_len"] for r in verify),
                     "mean_correct_drafts_per_verify": mean(r["correct_drafts"] for r in verify),
                     "median_recorded_step_cpu_ms": median(observed_steps)})
    rows.sort(key=lambda row: row["client_tpot_ms"], reverse=True)
    return {"scope": "Cold 32K instrumented run. Step CPU duration is shared and is not per-request device latency. Cohort comparison is descriptive, not an end-to-end performance score.",
            "accepted_phases_sha256": digest, "native_state_sha256": sha256(raw_state).hexdigest(),
            "matched_requests": len(rows), "highest_tpot_eight": group(rows[:8]),
            "remaining_twenty_four": group(rows[8:]), "requests": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("tools", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
