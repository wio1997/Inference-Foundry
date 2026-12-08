"""Join xLLM Prefill decisions to same-process requests in a diagnostic run."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from zoneinfo import ZoneInfo


DECISION = re.compile(
    r"^I(?P<stamp>\d{8} \S+) +\d+ scheduler_policy\.cpp:\d+\] "
    r"\[cold256_prefill_trace\] event=(?P<event>\w+) rid=(?P<id>\S+) dp=(?P<dp>-?\d+)"
    r" kv_tokens=(?P<kv>\d+) selected_tokens=(?P<selected>\d+)"
)


def timestamp(stamp, timezone):
    return datetime.strptime(stamp, "%Y%m%d %H:%M:%S.%f").replace(tzinfo=timezone).timestamp()


def completion_records(lines, pattern, start, end, timezone):
    records = {}
    for line in lines:
        m = pattern.search(line)
        if not m or (m["input"], m["output"], m["max"], m["hits"]) != ("262144", "1024", "1024", "0"):
            continue
        finish = timestamp(m["stamp"], timezone) - start
        if not 0 <= finish <= end - start + 1:
            continue
        if m["id"] in records:
            raise ValueError("Repeated request in the regular completion window")
        server_ttft = float(m["ttft"]) / 1000
        arrival = finish - float(m["total"]) / 1000
        records[m["id"]] = (arrival, arrival + server_ttft, finish)
    if len(records) != 32:
        raise ValueError("Expected 32 cold, full-length server completions")
    return records


def decision_records(lines, completions, start, timezone):
    decisions = defaultdict(list)
    for line in lines:
        m = DECISION.match(line)
        if m and m["id"] in completions:
            at = timestamp(m["stamp"], timezone) - start
            arrival, _, finish = completions[m["id"]]
            if arrival - .01 <= at <= finish + .01:
                decisions[m["id"]].append((at, m["event"], int(m["dp"]), int(m["kv"]), int(m["selected"])))
    return decisions


def summarize_request(ordinal, times, decisions):
    arrival, first, finish = times
    pre_first = [e for e in decisions if e[0] <= first + .01]
    selections = [e for e in pre_first if e[1] == "selected"]
    first_selected = selections[0][0] if selections else None
    blocked_before_selection = Counter(
        event for at, event, *_ in pre_first if event != "selected" and
        (first_selected is None or at < first_selected)
    )
    blocked_after_selection = Counter(event for at, event, *_ in pre_first
                                      if event != "selected" and first_selected is not None and at >= first_selected)
    return {
        "ordinal_by_server_arrival": ordinal,
        "server_arrival_s": arrival,
        "server_first_token_s": first,
        "server_finish_s": finish,
        "server_ttft_s": first - arrival,
        "arrival_to_first_prefill_selection_s": first_selected - arrival if selections else None,
        "first_selection_to_first_token_s": first - first_selected if selections else None,
        "largest_gap_between_prefill_selections_s": max(
            (later[0] - earlier[0] for earlier, later in zip(selections, selections[1:])), default=None
        ),
        "prefill_selected_chunks": len(selections),
        "prefill_selected_tokens": sum(e[4] for e in selections),
        "selected_dp_ranks": sorted({e[2] for e in selections}),
        "denial_samples_before_first_selection": blocked_before_selection,
        "denial_samples_after_first_selection_before_first_token": blocked_after_selection,
    }


def audit(run, completion_auditor, timezone):
    proof_path = run / "aisbench/formal_262144_validated.json"
    proof = proof_path.read_bytes()
    document = json.loads(proof)
    if (not document["steady_activity_passed"]
            or not document["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
        raise ValueError("The workload did not reach the cold, steady diagnostic window")
    timing = document["timing"]
    start, end = timing["SQLite_first_request_wall"], timing["SQLite_last_request_wall"]
    log = (run / "rank-0.log").read_bytes()
    lines = log.decode(errors="replace").splitlines()
    pattern = run_path(str(completion_auditor))["COMPLETION"]
    completions = completion_records(lines, pattern, start, end, timezone)
    decisions = decision_records(lines, completions, start, timezone)
    ordered = sorted(completions, key=lambda rid: completions[rid][0])
    requests = [summarize_request(i, completions[rid], decisions[rid]) for i, rid in enumerate(ordered, 1)]
    if not any(r["prefill_selected_chunks"] for r in requests):
        raise ValueError("Decision probe was not observed for the retained requests")
    return {
        "scope": "Diagnostic cold 256K C16 after warmup. Per-request selection and completion records share the same host clock and internal request ID. Selection marks scheduling, and does not measure device execution.",
        "qualification_sha256": sha256(proof).hexdigest(),
        "server_log_sha256": sha256(log).hexdigest(),
        "trace_requests_with_at_least_one_selection": sum(bool(r["prefill_selected_chunks"]) for r in requests),
        "requests": requests,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("completion_auditor", type=Path)
    p.add_argument("--server-timezone", required=True)
    args = p.parse_args()
    print(json.dumps(audit(args.run, args.completion_auditor, ZoneInfo(args.server_timezone)), indent=2))
