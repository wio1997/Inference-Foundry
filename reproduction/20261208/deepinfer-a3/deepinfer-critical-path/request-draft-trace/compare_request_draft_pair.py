"""Align two DeepInfer diagnostic runs by the complete frozen client input set."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median

TERMINAL = {
    32768: "e5dd710f24f74ff2854bac339db59e38ef1f681d4fb28cc295f3bdd1c150ab03",
    131072: "50132908266d8364a880d79e1252f173709a158174258ad6b87f49c6d0e19cf7",
}


def match_token_prefixes(prefix_map, streams, trace, formal_sha, trace_sha):
    raw = prefix_map.read_bytes()
    mapping = json.loads(raw)
    if mapping["formal_sha256"] != formal_sha or mapping["trace_sha256"] != trace_sha:
        raise ValueError("The token-prefix evidence does not bind this formal trace")
    by_prefix = {row["prompt_token_prefix_sha256"]: row for row in trace}
    prompts = mapping["client_input_to_token_prefix_sha256"]
    if prompts.keys() != streams.keys() or len(by_prefix) != len(prompts) or set(prompts.values()) != by_prefix.keys():
        raise ValueError("Token prefix map and frozen client requests are not a bijection")
    fields = ("rank", "speculative_rounds_with_golden_output", "accepted_draft_tokens", "proposed_draft_tokens")
    return ({client: {field: by_prefix[prefix][field] for field in fields} for client, prefix in prompts.items()},
            {"association_method": "exact_input_token_prefix", "assigned_requests": len(prompts),
             "prefix_map_sha256": sha256(raw).hexdigest(), "tokenizer_sha256": mapping["tokenizer_sha256"]})


def get_diagnostic(run, trace_path, profile, read_streams, load_times, clock_matches, prefix_map=None):
    root = run / "aisbench"
    raw = (root / f"formal_{profile}_validated.json").read_bytes()
    receipt = json.loads(raw)
    q = receipt["request"]
    if (q["phase"], q["input_tokens"], q["successful"], q["output_tokens"], q["max_concurrency"]) != (
        "formal", profile, 32, 1024, 16
    ) or not (q["exact_actual_inputs_match_shared_dataset"] and receipt["steady_activity_passed"]):
        raise ValueError("Expected a complete steady formal diagnostic with the frozen inputs")
    trace_raw = trace_path.read_bytes()
    traces = json.loads(trace_raw)
    formal_sha, trace_sha = sha256(raw).hexdigest(), sha256(trace_raw).hexdigest()
    if traces["formal_validation_sha256"] != formal_sha or len(traces["requests"]) != 32:
        raise ValueError("The trace is not bound to this diagnostic's 32 formal requests")
    fixed = (run / f"fixed-answer-{profile}.json").read_bytes()
    streams = read_streams(root, q, load_times)
    if prefix_map is None:
        counters, offset, uncertainty = clock_matches(
            streams, receipt["timing"]["SQLite_first_request_wall"], traces["requests"])
        association = {"association_method": "unique_completion_clock", "assigned_requests": len(counters),
                       "unique_clock_matches": len(counters), "clock_median_offset_seconds": offset,
                       "clock_match_bound_seconds": uncertainty}
    else:
        counters, association = match_token_prefixes(prefix_map, streams, traces["requests"], formal_sha, trace_sha)
    total = {"accepted": sum(row["accepted_draft_tokens"] for row in traces["requests"]),
             "proposed": sum(row["proposed_draft_tokens"] for row in traces["requests"])}
    return streams, counters, {
        "formal_sha256": formal_sha, "fixed_answer_sha256": sha256(fixed).hexdigest(),
        "trace_sha256": trace_sha, "round_total": total, **association,
        "last_client_input_sha256": max(streams, key=lambda k: streams[k][-1]),
    }


def compare(a_run, a_trace, b_run, b_trace, profile, tools, a_prefix=None, b_prefix=None):
    if (a_prefix is None) != (b_prefix is None):
        raise ValueError("Use the same counter association method for both diagnostics")
    a, m_a, proof_a = get_diagnostic(a_run, a_trace, profile, *tools, prefix_map=a_prefix)
    b, m_b, proof_b = get_diagnostic(b_run, b_trace, profile, *tools, prefix_map=b_prefix)
    if a.keys() != b.keys() or proof_a["fixed_answer_sha256"] != proof_b["fixed_answer_sha256"]:
        raise ValueError("The diagnostics disagree on frozen inputs or fixed answers")
    resolved = m_a.keys() & m_b.keys()
    if not resolved:
        raise ValueError("The data do not support any unique cross-run counter joins")

    def matched_row(key):
        def side(times, counters):
            row = times[key]
            return {"ttft_seconds": row[1] - row[0], "post_first_seconds": row[-1] - row[1],
                    "stream_intervals": len(row) - 2, "draft_counts": counters.get(key)}
        return {"input_sha256": key, "selected": side(a, m_a), "alternative": side(b, m_b)}

    def change(key, field):
        return m_b[key][field] - m_a[key][field]

    target = TERMINAL[profile]
    if target not in a:
        raise ValueError("The previously observed terminal input is missing from the replay")
    return {
        "input_tokens": profile,
        "scope": ("Exact frozen client inputs with native draft counters joined by the first 128 input tokens."
                  if a_prefix else "Exact frozen client inputs. Assign per-request device counters only where the bounded, same-host completion clock join is unique in the corresponding run."),
        "selected": proof_a, "alternative": proof_b, "matched_frozen_inputs": len(a),
        "requests_with_counters_in_both_runs": len(resolved),
        "matched_counter_median_proposed_delta": median(change(k, "proposed_draft_tokens") for k in resolved),
        "matched_counter_median_accepted_delta": median(change(k, "accepted_draft_tokens") for k in resolved),
        "matched_post_first_median_delta_seconds": median((b[k][-1]-b[k][1])-(a[k][-1]-a[k][1]) for k in a),
        "historical_terminal_input": matched_row(target),
        "requests": [matched_row(k) for k in sorted(a)],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("a_run", "a_trace", "b_run", "b_trace", "stream_tools", "timeline", "repeat_tools"):
        p.add_argument(name, type=Path)
    p.add_argument("--profile", type=int, default=32768, choices=tuple(TERMINAL))
    p.add_argument("--a-prefix-map", type=Path)
    p.add_argument("--b-prefix-map", type=Path)
    a = p.parse_args()
    result = compare(a.a_run, a.a_trace, a.b_run, a.b_trace, a.profile, (
        run_path(str(a.stream_tools))["read_streams"], run_path(str(a.timeline))["load_times"],
        run_path(str(a.repeat_tools))["clock_matches"],
    ), a.a_prefix_map, a.b_prefix_map)
    print(json.dumps(result, indent=2))
