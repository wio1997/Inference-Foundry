"""Compare the same frozen requests across a selected run and two index-fused runs."""

import argparse
from hashlib import sha256
import json
from os.path import commonprefix
from pathlib import Path
from runpy import run_path
from statistics import median

PROFILE = 131072
TAIL = "50132908266d8364a880d79e1252f173709a158174258ad6b87f49c6d0e19cf7"
FORMAL = {
    "selected": "b69e33835a55c79570b700c3a28a82db9e98c0062040fcbb04665128df15f4fb",
    "index_fused": "3418250973ddf4a05efeb282f2a5b1d11410750668c854f660e24510f2ad0435",
    "instrumented_index_fused": "8e8d743383483b06bb9506216af10151b418a6966c642b854f0d1926d6c055c6",
}
QUALITY = "3624106837d2630fcb3e0d1a6be7eadd49e82af9b343721f8636385c546f5525"


def get_run(directory, expected_sha, read_streams, load_times):
    root = directory / "aisbench"
    formal = (root / f"formal_{PROFILE}_validated.json").read_bytes()
    expected_hash = sha256(formal).hexdigest() == expected_sha
    quality_hash = sha256((directory / f"fixed-answer-{PROFILE}.json").read_bytes()).hexdigest() == QUALITY
    if not (expected_hash and quality_hash):
        raise ValueError("The stored formal phase or fixed answers differ")
    envelope = json.loads(formal)
    phase = envelope["request"]
    shape = (phase["input_tokens"], phase["successful"], phase["output_tokens"], phase["max_concurrency"])
    if shape != (PROFILE, 32, 1024, 16) or not (
        envelope["steady_activity_passed"] and phase["exact_actual_inputs_match_shared_dataset"]
    ):
        raise ValueError("Unexpected cold128K workload or steady-state verification")
    responses = {}
    timestamps = read_streams(root, phase, load_times, responses)
    return timestamps, responses, envelope["timing"]["SQLite_first_request_wall"]


def clock_matches(timestamps, first_request_wall, trace):
    if len(timestamps) != 32 or len(trace) != 32:
        raise ValueError("Clock matching requires all 32 client and server records")
    order = sorted(timestamps, key=lambda k: timestamps[k][-1])
    origin = min(times[0] for times in timestamps.values())
    client_ends = [first_request_wall + timestamps[key][-1] - origin for key in order]
    server = sorted(trace, key=lambda row: row["finished_wall_epoch_ns"])
    server_ends = [row["finished_wall_epoch_ns"] / 1e9 for row in server]
    offsets = [client - native for client, native in zip(client_ends, server_ends)]
    offset = median(offsets)
    deviation = max(abs(x - offset) for x in offsets)
    if deviation > 0.020:
        raise ValueError("Sorted server and client clocks do not align")
    bound = deviation + 0.020
    candidates = [[i for i, t in enumerate(server_ends) if abs(end - offset - t) <= bound]
                  for end in client_ends]
    unique = {}
    for key, possible in zip(order, candidates):
        if len(possible) == 1 and sum(possible[0] in group for group in candidates) == 1:
            row = server[possible[0]]
            unique[key] = {name: row[name] for name in (
                "rank", "speculative_rounds_with_golden_output", "accepted_draft_tokens", "proposed_draft_tokens")}
    return unique, offset, bound


def stream_context(timestamps, key):
    frames = timestamps[key]
    first, complete = frames[1], frames[-1]
    gaps = [right - left for left, right in zip(frames[1:], frames[2:])]
    intervals = sorted((max(first, t[0]), min(complete, t[1])) for k, t in timestamps.items()
                       if k != key and max(first, t[0]) < min(complete, t[1]))
    covered = 0.0
    end = first
    for left, right in intervals:
        covered += max(0.0, right - max(end, left))
        end = max(end, right)
    return {
        "post_first_seconds": complete - first,
        "stream_gap_count": len(gaps),
        "elapsed_seconds_in_gaps_longer_than_250ms": sum(gap for gap in gaps if gap > 0.250),
        "longest_stream_gap_seconds": max(gaps, default=0.0),
        "seconds_with_other_requests_waiting_for_first_token": covered,
    }


def compare(raw_runs, trace, read_streams, load_times):
    runs = {name: get_run(raw_runs[name], digest, read_streams, load_times) for name, digest in FORMAL.items()}
    keys = runs["selected"][0].keys()
    if len(keys) != 32 or any(run[0].keys() != keys for run in runs.values()):
        raise ValueError("The three cold128K runs did not use the same 32 frozen inputs")
    traced = runs["instrumented_index_fused"]
    if trace["formal_validation_sha256"] != FORMAL["instrumented_index_fused"]:
        raise ValueError("The draft trace belongs to a different run")
    match, offset, bound = clock_matches(traced[0], traced[2], trace["requests"])
    if TAIL not in match or max(traced[0], key=lambda k: traced[0][k][-1]) != TAIL:
        raise ValueError("The known final request did not match uniquely")

    descriptors = []
    for key in sorted(keys):
        predictions = {name: run[1][key] for name, run in runs.items()}
        if not all(isinstance(p, str) and p for p in predictions.values()):
            raise ValueError("Expected complete client prediction strings")
        pairings = (("selected", "index_fused"), ("selected", "instrumented_index_fused"),
                    ("index_fused", "instrumented_index_fused"))
        descriptors.append({
            "input_sha256": key,
            "response_lengths_characters": {name: len(p) for name, p in predictions.items()},
            "common_prefix_characters": {
                f"{a}__{b}": len(commonprefix((predictions[a], predictions[b]))) for a, b in pairings
            },
            "identical_response": {f"{a}__{b}": predictions[a] == predictions[b] for a, b in pairings},
            "post_first_seconds": {name: run[0][key][-1] - run[0][key][1] for name, run in runs.items()},
            "instrumented_draft_counts": match.get(key),
        })

    repeated = [row for row in descriptors if row["identical_response"]["index_fused__instrumented_index_fused"]]
    largest_change = max(repeated, key=lambda row: abs(row["post_first_seconds"]["index_fused"]
                                                        - row["post_first_seconds"]["instrumented_index_fused"]))
    return {
        "scope": "Matched free-generation prediction strings. Prefix length counts characters. Draft counts belong only to the instrumented run.",
        "formal_sha256": FORMAL,
        "matched_requests": len(keys),
        "identical_response_counts": {key: sum(r["identical_response"][key] for r in descriptors)
                                      for key in descriptors[0]["identical_response"]},
        "unique_clock_matches": len(match),
        "server_client_median_offset_seconds": offset,
        "unique_clock_match_maximum_seconds": bound,
        "terminal_request": next(r for r in descriptors if r["input_sha256"] == TAIL),
        "client_stream_context": {
            "terminal_request": {name: stream_context(run[0], TAIL) for name, run in runs.items()},
            "largest_timing_difference_with_identical_index_fused_text": {
                "input_sha256": largest_change["input_sha256"],
                "runs": {name: stream_context(run[0], largest_change["input_sha256"]) for name, run in runs.items()},
            },
        },
        "requests": descriptors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*FORMAL, "trace", "stream_tools", "timeline"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare({name: getattr(args, name) for name in FORMAL}, json.loads(args.trace.read_bytes()),
                     run_path(str(args.stream_tools))["read_streams"], run_path(str(args.timeline))["load_times"])
    print(json.dumps(result, indent=2))
