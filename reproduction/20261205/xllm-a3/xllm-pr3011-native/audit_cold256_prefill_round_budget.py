"""Reconstruct host-side xLLM Prefill rounds from the traced token budget."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import median
from zoneinfo import ZoneInfo


TOTAL_TOKENS = 32768


def group_selections(selections):
    rounds = []
    remaining = 0
    for entry in selections:
        nodes, tokens, budget = entry
        if not rounds or budget != remaining:
            rounds.append({"start_budget": budget, "counts": Counter(), "tokens": 0})
        round_info = rounds[-1]
        round_info["counts"][nodes] += tokens
        round_info["tokens"] += tokens
        remaining = budget - tokens
        if remaining < 0:
            raise ValueError("A traced selection exceeds its available token budget")
    return rounds


def summarize(run, trace_reader, completion_reader, timezone):
    raw = (run / "aisbench/formal_262144_validated.json").read_bytes()
    phase = json.loads(raw)
    if not phase["steady_activity_passed"] or not phase["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]:
        raise ValueError("Expected the same cold steady diagnostic window")
    log = (run / "rank-0.log").read_bytes()
    lines = log.decode(errors="replace").splitlines()
    trace = run_path(str(trace_reader))
    completion = run_path(str(completion_reader))["COMPLETION"]
    timing = phase["timing"]
    start, end = timing["SQLite_first_request_wall"], timing["SQLite_last_request_wall"]
    requests = trace["completion_records"](lines, completion, start, end, timezone)
    decision = re.compile(trace["DECISION"].pattern + r" new_queue=\d+ chunk_queue=\d+ decode_queue=\d+"
                          r" remaining_batch_tokens=(?P<budget>\d+) available_seq_slots=(?P<slots>\d+)")
    start_markers = {}
    selections = []
    rejected = Counter()
    for line in lines:
        event = decision.match(line)
        if not event or event["id"] not in requests:
            continue
        arrival, first, finish = requests[event["id"]]
        at = trace["timestamp"](event["stamp"], timezone) - start
        if not arrival - .01 <= at <= first + .01 or at > finish:
            continue
        budget, slots = int(event["budget"]), int(event["slots"])
        if event["event"] == "selected":
            start_markers.setdefault(event["id"], at)
            selections.append((int(event["dp"]), int(event["selected"]), budget))
        elif event["event"] == "round_budget":
            if not budget:
                rejected["token_budget_zero"] += 1
            elif not slots:
                rejected["sequence_budget_zero"] += 1
            else:
                rejected["both_token_and_sequence_budgets_positive"] += 1

    rounds = group_selections(selections)
    if len(start_markers) != 32 or sum(r["tokens"] for r in rounds) != 32 * 262144:
        raise ValueError("Incomplete traced Prefill selections")
    ranked = sorted(start_markers.values())
    complete = [r for r in rounds if r["start_budget"] == TOTAL_TOKENS]
    single_dp = [r["tokens"] for r in rounds if len(r["counts"]) == 1]
    at_budget = [r for r in complete if r["tokens"] == TOTAL_TOKENS]
    local_counts = [tokens for r in rounds for tokens in r["counts"].values()]
    above_one_chunk = sum(max(r["counts"].values()) > 8192 for r in rounds)
    return {
        "scope": "Host-only reconstruction from each successive Prefill selection's remaining aggregate token budget. Rounds without a selected Prefill are invisible. No device duration or discarded work is inferred.",
        "formal_diagnostic_sha256": sha256(raw).hexdigest(),
        "rank_zero_log_sha256": sha256(log).hexdigest(),
        "prefill_rounds_reconstructed": len(rounds),
        "prefill_rounds_starting_with_full_token_budget": len(complete),
        "selected_tokens_per_full_start_round_median": median(r["tokens"] for r in complete),
        "full_start_rounds_filling_token_budget": len(at_budget),
        "full_token_budget_rounds_by_number_of_prefill_dp_groups": dict(
            sorted(Counter(len(r["counts"]) for r in at_budget).items())
        ),
        "reconstructed_rounds_by_number_of_prefill_dp_groups": dict(sorted(Counter(len(r["counts"]) for r in rounds).items())),
        "single_dp_rounds_at_most_one_8192_token_chunk": sum(tokens <= 8192 for tokens in single_dp),
        "rounds_with_any_dp_above_8192_tokens": above_one_chunk,
        "maximum_selected_tokens_for_one_dp_in_a_round": max(local_counts),
        "first_selection_s_for_first_16": [round(t, 3) for t in ranked[:16]],
        "round_budget_denial_samples": dict(rejected),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "trace_reader", "completion_reader"):
        p.add_argument(name, type=Path)
    p.add_argument("--server-timezone", required=True)
    args = p.parse_args()
    print(json.dumps(summarize(args.run, args.trace_reader, args.completion_reader, ZoneInfo(args.server_timezone)), indent=2))
