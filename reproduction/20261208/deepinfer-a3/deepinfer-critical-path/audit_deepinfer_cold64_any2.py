"""Compare cold 64K client phases for qualified DeepInfer ANY intervals."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean, quantiles


def inspect(root, receipt, reader, gaps, timing, input_tokens):
    raw = receipt.read_bytes()
    document = json.loads(raw)
    if document["engine"] != "deepinfer":
        raise ValueError("Expected a DeepInfer receipt")
    phase, = (p for p in document["phases"] if p["input_tokens"] == input_tokens and p["phase"] == "formal")
    quality, = (p for p in document["fixed_answer_quality"] if p["input_tokens"] == input_tokens)
    if (quality["fixed_answer_exact"], quality["short_positive_controls_exact"]) != (16, 2):
        raise ValueError("The arm failed fixed-answer quality")
    streams, _ = reader(root.resolve(strict=True), phase)
    ttft = [(s[1] - s[0]) * 1000 for s in streams]
    tpot = [(s[-1] - s[1]) * 1000 / 1023 for s in streams]
    latency = {
        name + "_mean_ms": mean(values) for name, values in (("ttft", ttft), ("tpot", tpot))
    }
    latency.update({name + "_p99_ms": quantiles(values, n=100, method="inclusive")[-1]
                    for name, values in (("ttft", ttft), ("tpot", tpot))})
    return {
        "independent_receipt_sha256": sha256(raw).hexdigest(),
        "output_tps": phase["output_tokens_per_s"],
        "latency_ms": latency,
        "fixed_answers": quality,
        **timing(streams),
        **gaps(streams),
    }


def audit(args):
    load_times = run_path(str(args.reader))["load_times"]
    accepted_streams = run_path(str(args.accepted_streams))["accepted_streams"]
    gaps = run_path(str(args.gap_auditor))["summarize"]
    timing = run_path(str(args.client_timing))["client_timing"]

    def reader(root, phase):
        return accepted_streams(root, phase, load_times)

    base = inspect(args.control_root, args.control_receipt, reader, gaps, timing, args.input_tokens)
    candidate = inspect(args.candidate_root, args.candidate_receipt, reader, gaps, timing, args.input_tokens)
    control = args.control_interval
    interval = args.candidate_interval
    if control < 1 or interval < 1 or control == interval:
        raise ValueError("Expected two different positive interval values")
    return {
        "scope": (f"Same-host DeepInfer cold {args.input_tokens // 1024}K/C16,"
                  " 32 scored 1024-token requests and 16+2 fixed output checks per arm."),
        "change": f"DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL from {control} to {interval} during chunked mixed prefill and decode.",
        f"any_{control}": base,
        f"any_{interval}": candidate,
        "throughput_change_percent": (candidate["output_tps"] / base["output_tps"] - 1) * 100,
        "baseline_minus_candidate_wall_by_client_state_s": {
            name: base["wall_by_client_state_s"].get(name, 0) - candidate["wall_by_client_state_s"].get(name, 0)
            for name in ("waiting", "mixed", "streaming_only")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("control_root", "control_receipt", "candidate_root", "candidate_receipt", "reader",
                 "accepted_streams", "gap_auditor", "client_timing"):
        p.add_argument(name, type=Path)
    p.add_argument("--control-interval", type=int, default=1)
    p.add_argument("--candidate-interval", type=int, default=2)
    p.add_argument("--input-tokens", type=int, choices=(32768, 65536, 131072, 262144), default=65536)
    print(json.dumps(audit(p.parse_args()), indent=2))
