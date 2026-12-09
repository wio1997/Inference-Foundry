"""Quantify where the exact-paired cold32K draft-count changes occurred."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median

VLLM_TPS = 367.74565785364604
SELECTED_TPS = 267.04396238455536


def totals(rows, side):
    counters = [r[side]["draft_counts"] for r in rows]
    if any(entry is None for entry in counters):
        raise ValueError("Expected exact counter assignments for each request")
    return {key: sum(c[key] for c in counters) for key in (
        "speculative_rounds_with_golden_output", "accepted_draft_tokens", "proposed_draft_tokens")}


def cohort(rows):
    a, b = totals(rows, "selected"), totals(rows, "alternative")
    deltas = {k: b[k] - value for k, value in a.items()}
    return {
        "requests": len(rows),
        "selected": a,
        "alternative": b,
        "alternative_minus_selected": deltas,
        "requests_with_different_proposal_counts": sum(r["selected"]["draft_counts"]["proposed_draft_tokens"] !=
                                                           r["alternative"]["draft_counts"]["proposed_draft_tokens"] for r in rows),
        "requests_with_different_accepted_counts": sum(r["selected"]["draft_counts"]["accepted_draft_tokens"] !=
                                                           r["alternative"]["draft_counts"]["accepted_draft_tokens"] for r in rows),
        "paired_post_first_delta_median_seconds": median(
            r["alternative"]["post_first_seconds"] - r["selected"]["post_first_seconds"] for r in rows) if rows else None,
    }


def evaluate(selected, alternative, paired, generation_tools, stream_tools, timeline):
    raw = paired.read_bytes()
    evidence = json.loads(raw)
    if evidence["matched_frozen_inputs"] != 32 or evidence["requests_with_counters_in_both_runs"] != 32 or any(
        evidence[k]["association_method"] != "exact_input_token_prefix" for k in ("selected", "alternative")
    ):
        raise ValueError("Expected exact token-prefix joins for all 32 requests")
    measured = run_path(str(generation_tools))["measured"]
    read = run_path(str(stream_tools))["read_streams"]
    load = run_path(str(timeline))["load_times"]
    a, b = (measured(stage, evidence[key]["formal_sha256"], read, load)
            for stage, key in ((selected, "selected"), (alternative, "alternative")))
    rows = {r["input_sha256"]: r for r in evidence["requests"]}
    if a["replies"].keys() != b["replies"].keys() or a["replies"].keys() != rows.keys():
        raise ValueError("Counter rows and free-generation observations do not share the frozen input set")
    identical = [r for key, r in rows.items() if a["replies"][key] == b["replies"][key]]
    changed = [r for key, r in rows.items() if a["replies"][key] != b["replies"][key]]
    identical_stats, changed_stats = cohort(identical), cohort(changed)
    for side in ("selected", "alternative"):
        sums = evidence[side]["round_total"]
        if any(identical_stats[side][name] + changed_stats[side][name] != sums[key]
               for name, key in (("accepted_draft_tokens", "accepted"), ("proposed_draft_tokens", "proposed"))):
            raise ValueError("The cohort counts do not reproduce the exact-pair totals")

    ends = sorted(t[-1] for t in a["streams"].values())
    tail_only = ends[-1] - ends[-2]
    scenario_wall = a["duration_seconds"] - tail_only
    return {
        "scope": "Exact input and draft-counter associations, grouped by full free-generation string equality. The groups do not establish the cause of output drift.",
        "paired_accounting_sha256": sha256(raw).hexdigest(),
        "same_free_generation": identical_stats,
        "different_free_generation": changed_stats,
        "one_terminal_gap_counterfactual": {
            "scope": "Move only the last completion to the penultimate finish; all other client completions remain fixed.",
            "observed_selected_diagnostic_tps": a["output_tps"],
            "maximum_exclusive_tail_reduction_seconds": tail_only,
            "counterfactual_output_tps": 32768 / scenario_wall,
            "selected_formal_tps": SELECTED_TPS,
            "same_host_vllm_tps": VLLM_TPS,
            "remaining_seconds_to_vllm_even_after_this_counterfactual": scenario_wall - 32768 / VLLM_TPS,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("selected", "alternative", "paired", "generation_tools", "stream_tools", "timeline"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))
