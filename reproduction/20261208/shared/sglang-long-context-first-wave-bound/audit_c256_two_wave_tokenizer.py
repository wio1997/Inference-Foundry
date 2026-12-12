"""Compare qualified two-wave cold 256K with and without batched tokenization."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean

from audit_c256_two_waves_pair import observed_hits
from audit_early_decode_readback_pair import client_metrics
from audit_tp4_adaptive_pair_timeline import phases
from stage_c256_prefill_two_waves import QUALITY
from stage_c256_two_wave_tokenizer import FLAG, TWO_WAVE_ACCEPTED, normalized_args


def first_wave_latency(stage, clock, streams):
    first, last = (clock[key] for key in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    rows = sorted(streams.values(), key=lambda row: row[0])
    base = rows[0][0]
    raw = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
    offsets = sorted(row["wall"] - first for row in map(json.loads, raw.splitlines()) if first <= row["wall"] <= last)
    assert len(offsets) == len(rows) == 32
    submits = [row[0] - base for row in rows[:16]]
    if not offsets[15] < rows[16][0] - base or any(s > r for s, r in zip(submits, offsets[:16])):
        return {"initial_router_cohort_identified": False}
    pre_route = (sum(offsets[:16]) - sum(submits)) / 16
    ttft = mean(row[1] - row[0] for row in rows[:16])
    return {"initial_router_cohort_identified": True, "pre_route_mean_s": pre_route,
            "route_to_first_token_mean_s": ttft - pre_route, "initial_mean_ttft_s": ttft,
            "refill_mean_ttft_s": mean(row[1] - row[0] for row in rows[16:])}


def audit(reference, candidate, tools, route_audit):
    run_args = normalized_args(reference)
    assert normalized_args(candidate) == run_args[:-1] + [f"{run_args[-1]} {FLAG}"]
    examine = run_path(str(route_audit))["examine"]
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    profiles, streams = {}, {}
    for mode, stage, enabled in (("two_wave", reference, False), ("two_wave_tokenizer", candidate, True)):
        route = examine(stage, enabled, 262144)
        assert sha256((stage / "fixed-answer-262144.json").read_bytes()).hexdigest() == QUALITY
        receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
        report = json.loads(receipt.read_bytes())
        warmup, = (p for p in report["phase_checks"] if p["phase"] == "warmup")
        assert (warmup["input_tokens"], warmup["output_tokens"], warmup["max_concurrency"], warmup["successful"]) == (262144, 1024, 16, 16)
        assert warmup["exact_actual_inputs_match_shared_dataset"] and not warmup["steady_activity"]["observed_activity"]
        formal, = (p for p in report["phase_checks"] if p["phase"] == "formal")
        log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
        hits = observed_hits(log, formal["SQLite_timestamp_contract"])
        load = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
        rows, accepted = reader(receipt, load, 262144)
        assert accepted == route["accepted_phases_sha256"]
        if not enabled:
            assert accepted == TWO_WAVE_ACCEPTED
        streams[mode] = rows
        profiles[mode] = {**route, "metrics": client_metrics(rows), "client_phase_seconds": phases(rows),
                          "first_wave_latency": first_wave_latency(stage, formal["SQLite_timestamp_contract"], rows),
                          "fixed_answer_sha256": QUALITY, "two_wave_hits": hits}
    old, new = streams.values()
    assert new.keys() == old.keys() and len(new) == 32
    assert set(sorted(old, key=lambda key: old[key][0])[:16]) == set(sorted(new, key=lambda key: new[key][0])[:16])
    return {"scope": "Cold 256K C16 on one host. Dynamic tokenizer is the sole serving argument change.",
            "matched_requests": 32, "matched_initial_wave": 16, **profiles}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "tools", "route_audit"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
