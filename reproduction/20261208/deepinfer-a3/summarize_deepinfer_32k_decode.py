"""Summarize DeepInfer host step intervals inside a verified 32K sample."""

import hashlib
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path


ROW = re.compile(
    r"^\[INFO (\d\d-\d\d \d\d:\d\d:\d\d) stats_logger\.py:\d+\] "
    r"RANK (\d+), GPU \d+, step (\d+), \[(stats|cpu|cuda)\] \((.*)\)$"
)
TIMER = re.compile(r"([^ (|]+) cur[\d.]+ms/mean([\d.]+)ms/max[\d.]+ms/(\d+)calls")
COMPONENTS = (
    "run_workers", "launch_forward", "launch_dflash_decode_forward", "worker.post_process.sync",
    "schedule:cpp", "bubble", "pre_sampler_sync", "verification",
)
DEVICE_COMPONENTS = ("device_forward", "device_sample", "prefill_core_attn", "mlp")


def summarize(run, input_tokens=32768):
    receipt = json.loads((run / f"aisbench/formal_{input_tokens}_validated.json").read_text())
    request = receipt["request"]
    assert receipt["steady_activity_passed"] and request["exact_actual_inputs_match_shared_dataset"]
    assert (request["successful"], request["input_tokens"], request["output_tokens"], request["max_concurrency"]) == (
        32, input_tokens, 1024, 16,
    )
    first = receipt["timing"]["SQLite_first_request_wall"]
    last = receipt["timing"]["SQLite_last_request_wall"]
    year = datetime.fromtimestamp(first, timezone.utc).year
    log = run / "engine.log"
    logs = log.read_bytes()
    ranks = {}
    for line in logs.decode(errors="replace").splitlines():
        match = ROW.fullmatch(line)
        if match is None:
            continue
        timestamp, rank, step, kind, body = match.groups()
        elapsed = datetime.strptime(f"{year}-{timestamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        ranks.setdefault(int(rank), {}).setdefault(int(step), {})[kind] = (elapsed, body)

    summaries = {}
    for rank, steps in sorted(ranks.items()):
        previous = None
        intervals = {name: [] for name in ("engine_step:prefill", "engine_step:decode", *COMPONENTS)}
        device_intervals = {name: [] for name in DEVICE_COMPONENTS}
        forward_modes = {}
        acceptance = []
        for _, items in sorted(steps.items()):
            stats = items.get("stats")
            if stats is None:
                continue
            timestamp, body = stats
            if previous is not None and first <= previous and timestamp + 1 <= last:
                for label, target in (("cpu", intervals), ("cuda", device_intervals)):
                    timer_row = items.get(label)
                    if timer_row is not None:
                        for name, mean, count in TIMER.findall(timer_row[1]):
                            if name in target:
                                target[name].append((float(mean), int(count)))
                            if label == "cuda" and name.startswith("device_forward_"):
                                forward_modes.setdefault(name, []).append((float(mean), int(count)))
                verified = re.search(r"verified_tokens (\d+)", body)
                rate = re.search(r"avg_nextn_accept_rate ([\d.]+)%", body)
                if verified and int(verified.group(1)) and rate and previous >= first + 60:
                    acceptance.append(float(rate.group(1)))
            previous = timestamp

        def timer_stats(entries):
            calls = sum(count for _, count in entries)
            return {"windows": len(entries), "calls": calls,
                    "weighted_mean_ms": round(sum(mean * count for mean, count in entries) / calls, 3) if calls else None}

        summaries[str(rank)] = {
            "host_prefill_step": timer_stats(intervals["engine_step:prefill"]),
            "host_decode_step": timer_stats(intervals["engine_step:decode"]),
            "host_components_all_step_modes": {name: timer_stats(intervals[name]) for name in COMPONENTS},
            "device_components_all_step_modes": {name: timer_stats(device_intervals[name]) for name in DEVICE_COMPONENTS},
            "device_forward_by_mode": {name: timer_stats(entries) for name, entries in sorted(forward_modes.items())},
            "speculative_rolling_windows": len(acceptance),
            "median_reported_speculative_acceptance_percent": statistics.median(acceptance) if acceptance else None,
        }

    assert {rank for rank, values in summaries.items() if values["host_decode_step"]["calls"]} == {"0", "4", "8", "12"}
    return {"formal_details_sha256": receipt["detail_sha256"], "source_engine_log_sha256": hashlib.sha256(logs).hexdigest(),
            "ranks": summaries}


if __name__ == "__main__":
    scope = {
        "host_step_timing": "Independent engine CPU timer samples whose preceding and current emission are within the formal client wall window. Each count weights its rounded per-window mean.",
        "acceptance": "Median of overlapping StatsLogger windows after a 60-second lead-in. This is not pooled acceptance.",
        "limit": "Host and device components can be nested and cover both step modes. Device timers are summarized at emission boundaries and may report delayed CUDA-compatible NPU events. Some layer timers are scaled by the engine.",
    }
    report = {"scope": scope, "baseline": summarize(Path(sys.argv[1])), "normalize_once": summarize(Path(sys.argv[2]))}
    if len(sys.argv) == 4:
        run = Path(sys.argv[3])
        measurement = json.loads((run / "aisbench/measurement_scope.json").read_text())
        assert measurement["diagnostic_only"] and measurement["forward_mode_source_sha256"]
        diagnostic = summarize(run)
        for rank, item in diagnostic["ranks"].items():
            if item["host_decode_step"]["calls"]:
                assert any(name.startswith("device_forward_decode_") for name in item["device_forward_by_mode"]), rank
        diagnostic["measurement_scope"] = measurement
        report["diagnostic_forward_modes"] = diagnostic
    print(json.dumps(report, indent=2))
