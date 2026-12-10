"""Join the recurrent cold128K request's native prefix, counters, and client clock."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


TARGET_PROMPT = "4c74de91d9443a8758dede4f8872d588eca3b96d4d8ad724c7046c2e1506a538"
TARGET_CLIENT = "50132908266d8364a880d79e1252f173709a158174258ad6b87f49c6d0e19cf7"


def completion_clock(rows, streams, start):
    baseline = min(times[0] for times in streams.values())
    client = {key: times[-1] - baseline + start for key, times in streams.items()}
    ordered = sorted(client.values())
    server = sorted(row["finished_wall_epoch_ns"] / 1e9 for row in rows)
    if len(ordered) != len(server):
        raise ValueError("Client and server completion counts differ")
    offsets = [x - y for x, y in zip(ordered, server)]
    center = median(offsets)
    deviation = max(abs(x - center) for x in offsets)
    return client, center, deviation


def audit(run, helpers, readers, timeline):
    qual = run / "aisbench/formal_131072_validated.json"
    raw = qual.read_bytes()
    receipt = json.loads(raw)
    request = receipt["request"]
    if (request["input_tokens"], request["successful"], request["output_tokens"],
            request["max_concurrency"]) != (131072, 32, 1024, 16):
        raise ValueError("Unexpected cold128K window")
    collect = run_path(str(helpers / "extract_formal_draft_trace_rank_identity.py"))["summarize"]
    counts = run_path(str(helpers / "match_draft_trace_to_client_tail.py"))["summarize_counts"]
    trace = collect(run)
    if trace["formal_validation_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The draft trace differs from the accepted phase")
    rows = trace["requests"]
    target, = (row for row in rows if row["prompt_token_prefix_sha256"] == TARGET_PROMPT)

    prefix_files = list((run / "draft-prefix-trace").glob("draft-prefix-*.json"))
    prefix, = [json.loads(path.read_bytes()) for path in prefix_files]
    identity = ("prompt_token_prefix_sha256", "request_id_sha256", "rank")
    if not prefix["complete_prefix"] or any(prefix[key] != target[key] for key in identity):
        raise ValueError("The prefix file does not match the complete native target")
    if [row["position"] for row in prefix["positions"]] != list(range(1, 33)):
        raise ValueError("The emitted token prefix is incomplete")

    load = run_path(str(timeline))["load_times"]
    read = run_path(str(readers))["read_streams"]
    responses = {}
    streams = read(run / "aisbench", request, load, responses)
    start = receipt["timing"]["SQLite_first_request_wall"]
    ends, clock_offset, deviation = completion_clock(rows, streams, start)
    finish = target["finished_wall_epoch_ns"] / 1e9
    candidates = [key for key, end in ends.items()
                  if abs((end - finish) - clock_offset) <= deviation + .020]
    frames = streams[TARGET_CLIENT]
    result = {
        "scope": "Diagnostic run. Exact native request binding uses the frozen prompt prefix, rank and request ID. Clock matching has the observed deviation margin and does not identify execution dependencies.",
        "formal_validation_sha256": trace["formal_validation_sha256"],
        "engine_trace_sha256": trace["engine_trace_sha256"],
        "all_requests": counts(rows),
        "same_rank_other_requests": counts([r for r in rows if r["rank"] == target["rank"] and r is not target]),
        "target_native": {**target, **counts([target])},
        "target_prefix": prefix,
        "target_client": {
            "input_sha256": TARGET_CLIENT,
            "matched_by_completion_clock": candidates == [TARGET_CLIENT],
            "candidate_clock_matches": len(candidates),
            "last_client_request": max(streams, key=lambda key: streams[key][-1]) == TARGET_CLIENT,
            "ttft_s": frames[1] - frames[0],
            "post_first_s": frames[-1] - frames[1],
            "response_sha256": sha256(responses[TARGET_CLIENT].encode()).hexdigest(),
        },
        "completion_clock": {"median_client_minus_server_s": clock_offset,
                             "maximum_deviation_s": deviation},
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "helpers", "readers", "timeline"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
