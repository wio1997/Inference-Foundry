"""Independently compare two cold xLLM Decode opportunity arms."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def arm(pair, option, accepted_streams, load_times, gap_summary, timing_summary, input_tokens=32768):
    run = Path((pair / f"option-{option}-run.path").read_text().strip()).resolve(strict=True)
    recorded_option = int((run / "exclusive-decode-opportunity.txt").read_text())
    if recorded_option != option:
        raise ValueError("The runtime option differs from the arm")
    engine = (run / "scheduler-engine.sha256").read_text().strip()
    raw_receipt = (pair / f"option-{option}-sqlite.json").read_bytes()
    receipt = json.loads(raw_receipt)
    if receipt["engine"] != "xllm":
        raise ValueError("Expected an independent xLLM receipt")
    formal, = (p for p in receipt["phases"] if p["input_tokens"] == input_tokens and p["phase"] == "formal")
    streams, _ = accepted_streams(run / "aisbench", formal, load_times)
    quality, = (p for p in receipt["fixed_answer_quality"] if p["input_tokens"] == input_tokens)
    if (quality["fixed_answer_exact"], quality["short_positive_controls_exact"]) != (16, 2):
        raise ValueError("The arm did not pass fixed-answer quality")
    raw_ownership = (run / "aisbench/ownership.jsonl").read_bytes()
    samples = Counter((x["task_pids"], x["foreign_processes"])
                      for x in (json.loads(line) for line in raw_ownership.splitlines())
                      if x["phase"].startswith(f"formal_{input_tokens}"))
    if not samples or set(samples) != {(16, 0)}:
        raise ValueError("Each formal ownership sample must account for the 16 task processes")
    result = {
        "decode_after_prefill": recorded_option,
        "scheduler_engine_sha256": engine,
        "independent_sqlite_receipt_sha256": sha256(raw_receipt).hexdigest(),
        "output_tps": formal["output_tokens_per_s"],
        "latency_ms": formal["latency_ms"],
        "quality": quality,
        "formal_ownership_samples": samples[(16, 0)],
        "ownership_receipt_sha256": sha256(raw_ownership).hexdigest(),
        **timing_summary(streams),
        **gap_summary(streams),
    }
    if "kv_cache_budget_bytes" in receipt:
        result["kv_cache_budget_bytes"] = receipt["kv_cache_budget_bytes"]
    return result


def audit(args):
    if (args.pair / "pair.exit").read_text().strip() != "0":
        raise ValueError("The pair did not finish successfully")
    read = run_path(str(args.reader))["load_times"]
    streams = run_path(str(args.accepted_streams))["accepted_streams"]
    gaps = run_path(str(args.gap_auditor))["summarize"]
    timing = run_path(str(args.client_timing))["client_timing"]
    off, on = (arm(args.pair, i, streams, read, gaps, timing, args.input_tokens) for i in (0, 1))
    if on["scheduler_engine_sha256"] != off["scheduler_engine_sha256"]:
        raise ValueError("The paired engine differs")
    if on.get("kv_cache_budget_bytes") != off.get("kv_cache_budget_bytes"):
        raise ValueError("The paired KV cache budget differs")
    return {
        "scope": f"Same-host xLLM cold {args.input_tokens // 1024}K/C16, 32 requests × 1024 output tokens per arm, off then on.",
        "cold_prefix_verified_by_both_independent_receipts": True,
        "off": off,
        "on": on,
        "throughput_change_percent": (on["output_tps"] / off["output_tps"] - 1) * 100,
        "off_minus_on_wall_by_client_state_s": {
            state: off["wall_by_client_state_s"].get(state, 0) - on["wall_by_client_state_s"].get(state, 0)
            for state in ("waiting", "mixed", "streaming_only")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair", "reader", "accepted_streams", "gap_auditor", "client_timing"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--input-tokens", type=int, choices=(32768, 65536, 131072, 262144), default=32768)
    print(json.dumps(audit(parser.parse_args()), indent=2))
