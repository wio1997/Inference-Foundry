"""Compare overlapping client request states in two qualified cold phases."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys


def summarize(phase):
    events = []
    after_first = []
    before_first = []
    for request in phase["timestamps_s"]:
        start, first, end = (request[key] for key in ("start", "first_token", "end"))
        before_first.append(first - start)
        after_first.append(end - first)
        events.extend(((start, 1, 0), (first, -1, 1), (end, 0, -1)))
    wall_by_state = Counter()
    pending = streaming = 0
    previous = 0.0
    for instant, queued_delta, stream_delta in sorted(events):
        if instant > previous:
            state = ("mixed" if pending else "streaming_only") if streaming else (
                "waiting_only" if pending else "idle"
            )
            wall_by_state[state] += instant - previous
        pending += queued_delta
        streaming += stream_delta
        previous = instant

    # A C-limited benchmark must fit each unchanged stream and all stream-seconds into its wall time.
    concurrency = phase["peak_client_concurrency"]
    wall_lower_bound = max(max(after_first), sum(after_first) / concurrency)
    tokens = phase["valid_requests"] * phase["output_tokens_per_request"]
    return {
        "duration_s": phase["client_duration_s"],
        "output_tps": phase["output_tokens_per_s"],
        "mean_wait_to_first_token_s": mean(before_first),
        "mean_first_token_to_end_s": mean(after_first),
        "wall_by_client_state_s": dict(wall_by_state),
        "unchanged_post_first_span_wall_lower_bound_s": wall_lower_bound,
        "unchanged_post_first_span_tps_upper_bound": tokens / wall_lower_bound,
        "raw_sha256": phase["source_sha256"],
    }


def compare(packed_receipt, vllm_run, reference_tools):
    sys.path[:0] = (str(Path(__file__).resolve().parents[1]), str(reference_tools))
    from analyze_stream_timeline import load_times
    from export_sglang_receipt import inspect_phase

    raw = packed_receipt.read_bytes()
    packed = json.loads(raw)
    if not packed["steady_activity_passed"] or packed["changed_compile_artifacts"]:
        raise ValueError("The packed phase has not passed steady-run qualification")
    request = packed["request"]
    if request["phase"] != "formal":
        raise ValueError("The packed phase is not formal")
    length = request["input_tokens"]
    packed_phase = dict(
        request,
        SQLite_timestamp_contract=packed["timing"],
        steady_activity={"observed_activity": False},
    )
    vllm_receipt = (vllm_run / "accepted_phases.json").read_bytes()
    reference = json.loads(vllm_receipt)
    if reference["engine"] != "vllm":
        raise ValueError("Expected a qualified vLLM reference")
    reference_phase, = (
        item for item in reference["phase_checks"]
        if item["phase"] == "formal" and item["input_tokens"] == length
    )
    packed_result = summarize(inspect_phase(packed_receipt.parent, packed_phase, load_times))
    vllm_result = summarize(inspect_phase(vllm_run, reference_phase, load_times))
    return {
        "input_tokens": length,
        "requests_per_engine": 32,
        "output_tokens_per_request": 1024,
        "concurrency": 16,
        "deepinfer": packed_result,
        "vllm": vllm_result,
        "deepinfer_validated_sha256": hashlib.sha256(raw).hexdigest(),
        "vllm_accepted_phases_sha256": hashlib.sha256(vllm_receipt).hexdigest(),
        "vllm_run": reference["run_id"],
        "scope": "Client request states include scheduling, server execution and SSE delivery. "
                 "The bound preserves observed post-first spans. If a prefill change shortens "
                 "those spans through reduced interference, the bound no longer applies.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("packed_receipt", "vllm_run", "reference_tools"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.packed_receipt.resolve(), args.vllm_run.resolve(),
                             args.reference_tools.resolve()), indent=2))
