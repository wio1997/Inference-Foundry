"""Join the cold 32K Prefill decisions to their same-process completions."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from zoneinfo import ZoneInfo


DECISION = re.compile(
    r"^I(?P<stamp>\d{8} \S+) +\d+ scheduler_policy\.cpp:\d+\] "
    r"\[cold32_prefill_trace\] event=(?P<event>\w+) rid=(?P<id>\S+) "
    r"dp=(?P<dp>-?\d+) kv_tokens=(?P<kv>\d+) selected_tokens=(?P<selected>\d+)"
    r" new_queue=\d+ chunk_queue=\d+ decode_queue=\d+"
    r" remaining_batch_tokens=(?P<budget>\d+) available_seq_slots=(?P<slots>\d+)"
)


def collect_requests(lines, completion, timestamp, start, end, timezone, count=32):
    requests = {}
    for line in lines:
        m = completion.search(line)
        if not m or (m["input"], m["output"], m["max"], m["hits"]) != ("32768", "1024", "1024", "0"):
            continue
        finish = timestamp(m["stamp"], timezone) - start
        if not 0 <= finish <= end - start + 1:
            continue
        if m["id"] in requests:
            raise ValueError("Repeated completion for a diagnostic request")
        arrival = finish - float(m["total"]) / 1000
        requests[m["id"]] = arrival, arrival + float(m["ttft"]) / 1000, finish
    if len(requests) != count:
        raise ValueError(f"Expected {count} cold full-length server completions")
    return requests


def audit(run, parser256, completion_auditor, timezone, phase="formal"):
    validation = (run / f"aisbench/{phase}_32768_validated.json").read_bytes()
    receipt = json.loads(validation)
    count = 16 if phase == "warmup" else 32
    if (not receipt["steady_activity_passed"]
            or not receipt["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
        raise ValueError("The diagnostic requires a cold, steady window")
    if (receipt["request"]["successful"], receipt["request"]["max_concurrency"]) != (count, 16):
        raise ValueError("Unexpected request volume or concurrency for the selected phase")
    timing=receipt["timing"]
    start, end = timing["SQLite_first_request_wall"], timing["SQLite_last_request_wall"]
    log=(run / "rank-0.log").read_bytes()
    lines=log.decode(errors="replace").splitlines()
    helper=run_path(str(parser256))
    completion=run_path(str(completion_auditor))["COMPLETION"]
    completions=collect_requests(lines,completion,helper["timestamp"],start,end,timezone,count)
    decisions=defaultdict(list)
    at_budget=Counter()
    for line in lines:
        m=DECISION.match(line)
        if not m or m["id"] not in completions:
            continue
        instant=helper["timestamp"](m["stamp"],timezone)-start
        begin,first,finish=completions[m["id"]]
        if not begin-.01<=instant<=min(first+.01,finish):
            continue
        decisions[m["id"]].append((instant,m["event"],int(m["dp"]),int(m["kv"]),int(m["selected"])))
        if m["event"]=="round_budget":
            budget,slots=int(m["budget"]),int(m["slots"])
            at_budget["tokens_zero" if not budget else "slots_zero" if not slots else "both_positive"]+=1
    requests = []
    ordered = sorted(completions, key=lambda rid: completions[rid][0])
    for ordinal, rid in enumerate(ordered, 1):
        row = helper["summarize_request"](ordinal, completions[rid], decisions[rid])
        selections = [
            {"at_s": at, "dp": dp, "kv_tokens_before": kv, "selected_tokens": tokens}
            for at, event, dp, kv, tokens in decisions[rid]
            if event == "selected"
        ]
        if row["prefill_selected_tokens"] != 32768 or sum(s["selected_tokens"] for s in selections) != 32768:
            raise ValueError("Incomplete Prefill work in the request trace")
        row["prefill_selections"] = selections
        row["first_to_last_prefill_selection_s"] = selections[-1]["at_s"] - selections[0]["at_s"]
        row["last_prefill_selection_to_first_token_s"] = completions[rid][1] - selections[-1]["at_s"]
        requests.append(row)
    return {
        "scope":"Primary 910C cold 32K C16 host trace. This is a diagnostic window, not a performance score. Scheduler timestamps are not device intervals.",
        "phase":phase,
        "qualification_sha256":sha256(validation).hexdigest(),
        "server_log_sha256":sha256(log).hexdigest(),
        "round_budget_denial_samples":dict(at_budget),"requests":requests,
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","parser256","completion_auditor"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--server-timezone",required=True)
    parser.add_argument("--phase",choices=("warmup","formal"),default="formal")
    args=parser.parse_args()
    print(json.dumps(audit(args.run,args.parser256,args.completion_auditor,ZoneInfo(args.server_timezone),args.phase),indent=2))
