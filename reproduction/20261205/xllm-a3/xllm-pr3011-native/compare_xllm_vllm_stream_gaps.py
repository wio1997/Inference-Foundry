"""Use the common client stream-gap audit for qualified xLLM and vLLM runs."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path


def compare(x_run, v_run, x_sqlite_receipt, input_tokens, stream_reader, x_reader, gap_auditor):
    load_times = run_path(str(stream_reader))["load_times"]
    read_xllm = run_path(str(x_reader))["read_qualified_streams"]
    common = run_path(str(gap_auditor))
    raw_path = x_run / f"formal_{input_tokens}_validated.json"
    raw = raw_path.read_bytes()
    x_validated = json.loads(raw)
    request = x_validated["request"]
    timing = x_validated["timing"]
    if (request["phase"], request["successful"], request["output_tokens"], request["max_concurrency"]) != (
        "formal", 32, 1024, 16
    ):
        raise ValueError("Expected the frozen xLLM workload")
    if (not request["exact_actual_inputs_match_shared_dataset"]
            or not x_validated["steady_activity_passed"]
            or not x_validated["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
            or not timing["SQLite_contained_by_CLI_wall"]):
        raise ValueError("Expected an accepted, cold, steady xLLM phase")
    receipt = json.loads(x_sqlite_receipt.read_bytes())
    phase, = (p for p in receipt["phases"] if p["phase"] == "formal" and p["input_tokens"] == input_tokens)
    if phase["accepted_request_receipt_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The xLLM independent receipt names a different phase")
    db, x_streams = read_xllm(x_run, request, phase, load_times)
    x_duration = max(s[-1] for s in x_streams) - min(s[0] for s in x_streams)
    if not math.isclose(x_duration, phase["client_duration_s"], abs_tol=0.001):
        raise ValueError("The xLLM streams differ from the accepted client duration")
    v_streams, v_duration, v_details = common["read_phase"](v_run, input_tokens, load_times)

    return {
        "input_tokens": input_tokens,
        "source": {
            "xllm_validation_sha256": sha256(raw).hexdigest(),
            "xllm_db_sha256": db,
            "vllm_details_sha256": v_details,
        },
        "scope": "Client SSE intervals, classified by each midpoint's in-flight request state. Frame intervals do not count tokens or identify device-side stalls.",
        "xllm": {"duration_s": x_duration, **common["summarize"](x_streams)},
        "vllm": {"duration_s": v_duration, **common["summarize"](v_streams)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("x_run", "v_run", "x_sqlite_receipt", "stream_reader", "x_reader", "gap_auditor"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--input-tokens", type=int, required=True)
    args = parser.parse_args()
    paths = [getattr(args, name).resolve(strict=True) for name in (
        "x_run", "v_run", "x_sqlite_receipt", "stream_reader", "x_reader", "gap_auditor"
    )]
    print(json.dumps(compare(*paths[:3], args.input_tokens, *paths[3:]), indent=2))
