"""Match completed DeepInfer draft counters to a bounded client tail clock."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median

PAIRED_PRIOR_TAIL = "50132908266d8364a880d79e1252f173709a158174258ad6b87f49c6d0e19cf7"


def summarize_counts(rows):
    if not all(0 <= row["accepted_draft_tokens"] <= row["proposed_draft_tokens"] for row in rows):
        raise ValueError("Unexpected accepted or proposed draft count")
    proposed = sum(row["proposed_draft_tokens"] for row in rows)
    accepted = sum(row["accepted_draft_tokens"] for row in rows)
    return {"requests": len(rows), "proposed_draft_tokens": proposed, "accepted_draft_tokens": accepted,
            "acceptance_fraction": accepted / proposed if proposed else None}


def match_completions(rows, clients, start):
    if len(rows) != 32 or len(clients) != 32:
        raise ValueError("Expected 32 formal trace records and client rows")
    server = sorted(rows, key=lambda row: row["finished_wall_epoch_ns"])
    end_order = sorted(clients, key=lambda key: clients[key][-1])
    anchor = min(v[0] for v in clients.values())
    affine = [(clients[key][-1] - anchor) + start for key in end_order]
    server_ends = [row["finished_wall_epoch_ns"] / 1e9 for row in server]
    offsets = [a - b for a, b in zip(affine, server_ends)]
    median_offset = median(offsets)
    maximum_deviation = max(abs(v - median_offset) for v in offsets)
    # Add the diagnostic window reader's 20 ms clock margin. A terminal match
    # is only reported when the closest alternatives are outside that margin.
    margin = maximum_deviation + 0.020
    options = [row for stamp, row in zip(server_ends, server)
               if abs((affine[-1] - stamp) - median_offset) <= margin]
    client_separation = affine[-1] - affine[-2]
    terminal = None
    if len(options) == 1 and client_separation > 2 * margin:
        observed = options[0]
        request = end_order[-1]
        frames = clients[request]
        start_s, first_s, end_s = frames[0], frames[1], frames[-1]
        total = observed["proposed_draft_tokens"]
        terminal = {
            "client_input_sha256": request,
            "matches_prior_uninstrumented_candidate_tail": request == PAIRED_PRIOR_TAIL,
            "rank": observed["rank"],
            "client_post_first_seconds": end_s - first_s,
            "client_ttft_seconds": first_s - start_s,
            "speculative_rounds_with_golden_output": observed["speculative_rounds_with_golden_output"],
            "proposed_draft_tokens": total,
            "accepted_draft_tokens": observed["accepted_draft_tokens"],
            "acceptance_fraction": observed["accepted_draft_tokens"] / total if total else None,
            "client_minus_server_finish_seconds": affine[-1] - observed["finished_wall_epoch_ns"] / 1e9,
        }
    return {"sorted_completion_median_delay_seconds": median_offset,
            "sorted_completion_maximum_deviation_seconds": maximum_deviation,
            "client_tail_separation_seconds": client_separation,
            "possible_terminal_matches": len(options),
            "terminal_match": terminal}


def main():
    parser = argparse.ArgumentParser()
    for name in ("trace", "native_run", "stream_tools", "timeline"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text())
    root = args.native_run / "aisbench"
    raw = (root / "formal_131072_validated.json").read_bytes()
    if trace["formal_validation_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The trace does not match the diagnostic formal window")
    native = json.loads(raw)
    reader = run_path(str(args.stream_tools))["read_streams"]
    load_times = run_path(str(args.timeline))["load_times"]
    clients = reader(root, native["request"], load_times)
    rows = trace["requests"]
    ranks = sorted({row["rank"] for row in rows})
    result = {
        "scope": "Diagnostic only. Paired client and server completion times use the recorded formal clock anchor. The golden token is excluded from each emitted speculation count.",
        "formal_validation_sha256": trace["formal_validation_sha256"],
        "all_requests": summarize_counts(rows),
        "by_rank": {rank: summarize_counts([row for row in rows if row["rank"] == rank]) for rank in ranks},
        "same_host_clock_match": match_completions(rows, clients, native["timing"]["SQLite_first_request_wall"]),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
