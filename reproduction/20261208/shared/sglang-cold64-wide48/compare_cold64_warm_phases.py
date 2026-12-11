"""Separate the cold 64K width experiment's waiting, mixed and streaming costs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import mean, quantiles


NARROW = "848189de4a560626850e571ed06137fe8e3ccc6871ae647e4202f4c370278189"
INPUT, OUTPUT, CONCURRENCY = 65536, 1024, 16
PREFILL = re.compile(r"^\[([^ ]+ [^ ]+) DP(\d+) TP(\d+) .*?\] Prefill batch, "
                     r"#new-seq: \d+, #new-token: (\d+).*?#running-req: (\d+)")
DECODE = re.compile(r"^\[([^ ]+ [^ ]+) DP(\d+) TP(\d+) .*?\] Decode batch")


def as_wall(stamp):
    return datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def report(stage, reader, phases, phase_name, expected_receipt=None):
    receipt, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    raw = receipt.read_bytes()
    if expected_receipt:
        assert sha256(raw).hexdigest() == expected_receipt
    phase, = (p for p in json.loads(raw)["phase_checks"] if p["phase"] == phase_name and p["input_tokens"] == INPUT)
    count = 16 if phase_name == "warmup" else 32
    assert (phase["successful"], phase["output_tokens"], phase["max_concurrency"]) == (count, OUTPUT, CONCURRENCY)
    assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    load = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    streams = reader(receipt.parent, phase, load, expected_count=count)
    timing = phases(streams)
    total = sum(timing.values())
    clock = phase["SQLite_timestamp_contract"]
    assert abs(clock["duration_s"] - total) < 1e-6
    start, end = (clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])
    first_sse_s = min(events[1] for events in streams.values()) - min(events[0] for events in streams.values())
    assert abs(first_sse_s - timing["waiting_only"]) < 1e-6
    sizes = [Counter() for _ in range(4)]
    by_active = [Counter() for _ in range(4)]
    before_sse = [Counter() for _ in range(4)]
    first_prefill = [None for _ in range(4)]
    decode_logs_before_sse = 0
    path = stage / "runtime/baseline/sglang/server.log"
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            m = PREFILL.search(line)
            if m is None:
                decode_event = DECODE.search(line)
                if decode_event and int(decode_event[3]) % 4 == 0:
                    wall = as_wall(decode_event[1])
                    if start - 1 <= wall and wall + 1 <= start + first_sse_s:
                        decode_logs_before_sse += 1
                continue
            stamp, dp, rank, rows, running = m.groups()
            if int(rank) % 4:
                continue
            wall = as_wall(stamp)
            if start - 1 <= wall <= end:
                index = int(dp)
                sizes[index][int(rows)] += 1
                by_active[index][int(running)] += 1
                if first_prefill[index] is None:
                    first_prefill[index] = wall - start
                if wall + 1 <= start + first_sse_s:
                    before_sse[index][int(rows)] += 1
    totals = [sum(rows * occurrences for rows, occurrences in group.items()) for group in sizes]
    assert sum(totals) == INPUT * count
    ttft = [row[1] - row[0] for row in streams.values()]
    decode = [row[-1] - row[1] for row in streams.values()]
    tpot = [delta * 1000 / (OUTPUT - 1) for delta in decode]
    earliest_prefill = min(first_prefill)
    return set(streams), {"prefill_rows_histogram_by_dp": sizes,
                          "prefill_batches_by_dp": [sum(group.values()) for group in sizes],
                          "prefill_input_rows_by_dp": totals,
                          "running_at_prefill_by_dp": by_active, "client_phases_s": timing,
                          "wall_s": total, "output_tps": count * OUTPUT / total,
                          "mean_ttft_s": mean(ttft), "p99_ttft_s": quantiles(ttft, n=100, method="inclusive")[98],
                          "mean_post_first_s": mean(decode), "mean_tpot_ms": mean(tpot),
                          "p99_tpot_ms": quantiles(tpot, n=100, method="inclusive")[98],
                          "prefill_before_first_sse": {
                              "server_log_resolution_s": 1, "first_sse_s": first_sse_s,
                              "first_logged_prefill_floor_by_dp_s": first_prefill,
                              "from_earliest_prefill_log_to_first_sse_s":
                                  [first_sse_s - earliest_prefill - 1, first_sse_s - earliest_prefill],
                              "complete_second_prefill_rows_by_dp": before_sse,
                              "complete_second_decode_log_count": decode_logs_before_sse},
                          "details_sha256": phase["details_sha256"]}


def compare(narrow, wide, tools, phase="warmup"):
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["read_streams"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    a, left = report(narrow, reader, phases, phase, NARROW)
    b, right = report(wide, reader, phases, phase)
    assert a == b
    return {"scope": "Diagnostic comparison of matched steady requests. Effective chunk and KV cap differ.",
            "phase": phase,
            "narrow_kv_token_cap": 1100000, "wide_kv_token_cap": 800000, "matched_frozen_inputs": len(a),
            "narrow": left, "wide": right,
            "wide_minus_narrow_client_phase_s": {k: right["client_phases_s"][k] - left["client_phases_s"][k]
                                                  for k in left["client_phases_s"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("narrow", "wide", "tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--phase", choices=("warmup", "formal"), default="warmup")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
