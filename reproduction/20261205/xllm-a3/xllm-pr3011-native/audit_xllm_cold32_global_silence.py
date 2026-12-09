"""Bound the 32K throughput opportunity in retained client-wide SSE gaps."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path


def audit_arm(run, receipt, stream_reader, reader, target_tps):
    raw_receipt = receipt.read_bytes()
    accepted = json.loads(raw_receipt)
    formal, = (p for p in accepted["phases"] if p["phase"] == "formal" and p["input_tokens"] == 32768)
    if accepted["engine"] != "xllm" or (formal["valid_requests"], formal["output_tokens_per_request"],
                                         formal["peak_client_concurrency"]) != (32, 1024, 16):
        raise ValueError("Expected the qualified xLLM cold 32K C16 workload")
    read = run_path(str(stream_reader))["load_times"]
    qualified = run_path(str(reader))["read_qualified_streams"]
    raw = (run / "formal_32768_validated.json").read_bytes()
    validated = json.loads(raw)
    if formal["accepted_request_receipt_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The SQLite receipt refers to another run")
    if (not validated["steady_activity_passed"]
            or not validated["request"]["exact_actual_inputs_match_shared_dataset"]
            or not validated["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
        raise ValueError("Expected a frozen, cold and steady formal phase")
    digest, streams = qualified(run, validated["request"], formal, read)
    origin = min(times[0] for times in streams)
    wall = max(times[-1] for times in streams) - origin
    if not math.isclose(wall, formal["client_duration_s"], rel_tol=0, abs_tol=0.001):
        raise ValueError("Stream span differs from the formal receipt")
    frames = sorted({stamp for times in streams for stamp in times[1:-1]})
    gaps = []
    for begin, end in zip(frames, frames[1:]):
        elapsed = end - begin
        if elapsed <= 0.25:
            continue
        streaming = sum(times[1] <= begin and end <= times[-1] for times in streams)
        if streaming:
            gaps.append({
                "start_s": begin - origin,
                "end_s": end - origin,
                "duration_s": elapsed,
                "streaming_throughout": streaming,
                "waiting_at_start": sum(times[0] <= begin < times[1] for times in streams),
                "arrivals_inside": sum(begin < times[0] < end for times in streams),
            })
    gaps.sort(key=lambda gap: -gap["duration_s"])
    tokens = formal["valid_requests"] * formal["output_tokens_per_request"]
    needed = wall - tokens / target_tps
    windows = {}
    for name, subset in (("all", gaps), ("with_prefill_pending", [g for g in gaps if g["waiting_at_start"]])):
        excess = sum(g["duration_s"] - 0.25 for g in subset)
        windows[name] = {
            "gap_count": len(subset),
            "gap_seconds": sum(g["duration_s"] for g in subset),
            "excess_over_250ms_s": excess,
            "wall_if_all_gaps_trimmed_s": wall - excess,
            "remaining_gap_to_vllm_wall_s": max(0, needed - excess),
        }
    return {
        "receipt_sha256": sha256(raw_receipt).hexdigest(),
        "sqlite_sha256": digest,
        "engine_sha256": (run.parent / "scheduler-engine.sha256").read_text().strip(),
        "observed_tps": tokens / wall,
        "wall_s": wall,
        "seconds_to_save": needed,
        "gap_windows": windows,
        "top_8": gaps[:8],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=3, metavar=("LABEL", "AISBENCH_RUN", "SQLITE_RECEIPT"), action="append", required=True)
    parser.add_argument("--stream-reader", type=Path, required=True)
    parser.add_argument("--qualified-reader", type=Path, required=True)
    parser.add_argument("--reference-tps", type=float, required=True)
    args = parser.parse_args()
    arms = {
        label: audit_arm(Path(run), Path(receipt), args.stream_reader, args.qualified_reader, args.reference_tps)
        for label, run, receipt in args.arm
    }
    print(json.dumps({
        "scope": "Qualified cold 32K client-wide SSE gaps with at least one stream active throughout. "
                 "Each disjoint gap is counted once. The trim scenario fixes all other observed wall time. "
                 "It does not count tokens or identify server stalls.",
        "vllm_reference_tps": args.reference_tps,
        "arms": arms,
    }, indent=2))
