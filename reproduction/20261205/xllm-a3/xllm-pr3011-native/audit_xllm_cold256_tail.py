"""Compare the same 256K prompts and locate stalls in accepted client streams."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from zoneinfo import ZoneInfo


def accepted_formal(path, engine):
    raw = path.read_bytes()
    report = json.loads(raw)
    if report["engine"] != engine:
        raise ValueError(f"Unexpected engine in {path.name}")
    phase, = (p for p in report["phases"] if p["input_tokens"] == 262144 and p["phase"] == "formal")
    return phase, sha256(raw).hexdigest()


def prompt_identity(root, phase):
    details_name, = (name for name in phase["source_sha256"] if name.endswith("_details.jsonl"))
    raw = (root / details_name).read_bytes()
    if sha256(raw).hexdigest() != phase["source_sha256"][details_name]:
        raise ValueError("Prompt identities were read from an unexpected request file")
    return [sha256(json.dumps(row["input"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            for row in (json.loads(line) for line in raw.splitlines() if line.strip())]


def client_timing(streams):
    origin = min(times[0] for times in streams)
    finish = max(times[-1] for times in streams)
    windows = defaultdict(float)
    edges = sorted({mark for s in streams for mark in (s[0], s[1], s[-1])})
    for start, end in zip(edges, edges[1:]):
        waiting = any(s[0] <= start < s[1] for s in streams)
        streaming = any(s[1] <= start < s[-1] for s in streams)
        windows["mixed" if waiting and streaming else "waiting" if waiting else
                "streaming_only" if streaming else "idle"] += end - start
    frames = sorted({mark for s in streams for mark in s[1:-1]})
    long_gaps = []
    for start, end in zip(frames, frames[1:]):
        streaming = sum(s[1] <= start < s[-1] for s in streams)
        waiting = sum(s[0] <= start < s[1] for s in streams)
        if end - start > 1:
            long_gaps.append({"start_s": start - origin, "end_s": end - origin, "duration_s": end - start,
                              "initial_waiting": waiting, "initial_streaming": streaming,
                              "new_requests_inside": sum(start < s[0] < end for s in streams)})
    groups = []
    arrival_order = sorted(streams, key=lambda s: s[0])
    for cohort in (arrival_order[:16], arrival_order[16:]):
        delays = [t[1] - t[0] for t in cohort]
        groups.append({"median_ttft_s": median(delays), "max_ttft_s": max(delays),
                       "last_first_frame_s": max(s[1] for s in cohort) - origin})
    return {
        "wall_s": finish - origin,
        "wall_by_client_state_s": dict(sorted(windows.items())),
        "arrivals_first_16_then_refills": groups,
        "seconds_in_frame_gaps_gt_1s_with_initial_streams": sum(g["duration_s"] for g in long_gaps
                                                                 if g["initial_streaming"]),
        "largest_five_frame_gaps": sorted(long_gaps, key=lambda g: -g["duration_s"])[:5],
    }


def audit(args):
    accepted_streams = run_path(str(args.accepted_streams))["accepted_streams"]
    load_times = run_path(str(args.reader))["load_times"]
    summarize = run_path(str(args.gap_auditor))["summarize"]
    server = run_path(str(args.server_auditor))
    x, x_receipt = accepted_formal(args.xllm_receipt, "xllm")
    v, v_receipt = accepted_formal(args.vllm_receipt, "vllm")
    x_streams, _ = accepted_streams(args.xllm_root, x, load_times)
    v_streams, _ = accepted_streams(args.vllm_root, v, load_times)
    x_ids = prompt_identity(args.xllm_root, x)
    v_ids = prompt_identity(args.vllm_root, v)
    if len(set(x_ids)) != 32 or set(x_ids) != set(v_ids):
        raise ValueError("Expected the same 32 uniquely identifiable prompts")
    v_by_input = dict(zip(v_ids, v_streams))
    x_origin = min(s[0] for s in x_streams)
    v_origin = min(s[0] for s in v_streams)
    refills_in_x = sorted(zip(x_ids, x_streams), key=lambda item: item[1][0])[16:]
    slow_refills = []
    for rank, (key, stream) in enumerate(refills_in_x, 17):
        if stream[1] - stream[0] > 200:
            other = v_by_input[key]
            slow_refills.append({"xllm_arrival_ordinal": rank, "xllm_start_s": stream[0] - x_origin,
                                 "xllm_first_s": stream[1] - x_origin, "xllm_ttft_s": stream[1] - stream[0],
                                 "vllm_start_s": other[0] - v_origin, "vllm_first_s": other[1] - v_origin,
                                 "vllm_ttft_s": other[1] - other[0]})
    proof_path = args.xllm_root / "formal_262144_validated.json"
    proof_bytes = proof_path.read_bytes()
    proof = json.loads(proof_bytes)
    if sha256(proof_bytes).hexdigest() != x["accepted_request_receipt_sha256"]:
        raise ValueError("The server clock is not from the accepted xLLM window")
    log = args.xllm_root.parent / "rank-0.log"
    raw_log = log.read_bytes()
    observations = server["observations"](raw_log.decode(errors="replace"), proof["request"],
                                          proof["timing"], ZoneInfo(args.server_timezone))
    finish = sorted(row["end"] for row in x["timestamps_s"])
    finish_error = max(abs(row["finish_s"] - mark) for row, mark in zip(observations, finish))
    if finish_error > .05:
        raise ValueError("Server completion timestamps do not align with the client window")
    return {
        "scope": "Same-host accepted cold 256K/C16 windows, 32 matched prompts and 1024 output tokens per request.",
        "boundary": "SSE timestamps and ordered server completion marks. Client time before the first frame includes both queue and Prefill. No per-step or device attribution is implied.",
        "inputs": {"xllm_receipt_sha256": x_receipt, "vllm_receipt_sha256": v_receipt,
                   "xllm_server_log_sha256": sha256(raw_log).hexdigest()},
        "xllm": {**client_timing(x_streams), **summarize(x_streams)},
        "vllm": {**client_timing(v_streams), **summarize(v_streams)},
        "xllm_refills_with_ttft_over_200s": slow_refills,
        "xllm_server": {**server["summarize"](observations), "max_sorted_finish_difference_s": finish_error},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("xllm_root", "xllm_receipt", "vllm_root", "vllm_receipt", "reader",
                 "accepted_streams", "gap_auditor", "server_auditor"):
        p.add_argument(name, type=Path)
    p.add_argument("--server-timezone", required=True)
    print(json.dumps(audit(p.parse_args()), indent=2))
