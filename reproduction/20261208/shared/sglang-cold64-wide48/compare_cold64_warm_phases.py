"""Bisect the warm-window cost of the cold 64K 48K-width combination."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import mean


NARROW = "848189de4a560626850e571ed06137fe8e3ccc6871ae647e4202f4c370278189"
INPUT, OUTPUT, COUNT = 65536, 1024, 16
PREFILL = re.compile(r"^\[([^ ]+ [^ ]+) DP(\d+) TP(\d+) .*?\] Prefill batch, "
                     r"#new-seq: \d+, #new-token: (\d+).*?#running-req: (\d+)")


def report(stage, reader, phases, expected_receipt=None):
    receipt, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    raw = receipt.read_bytes()
    if expected_receipt:
        assert sha256(raw).hexdigest() == expected_receipt
    phase, = (p for p in json.loads(raw)["phase_checks"] if p["phase"] == "warmup" and p["input_tokens"] == INPUT)
    assert (phase["successful"], phase["output_tokens"], phase["max_concurrency"]) == (COUNT, OUTPUT, COUNT)
    assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    load = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    streams = reader(receipt.parent, phase, load, expected_count=COUNT)
    timing = phases(streams)
    total = sum(timing.values())
    clock = phase["SQLite_timestamp_contract"]
    assert abs(clock["duration_s"] - total) < 1e-6
    sizes = [Counter() for _ in range(4)]
    by_active = [Counter() for _ in range(4)]
    path = stage / "runtime/baseline/sglang/server.log"
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            m = PREFILL.search(line)
            if m is None:
                continue
            stamp, dp, rank, rows, running = m.groups()
            if int(rank) % 4:
                continue
            wall = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            if clock["SQLite_first_request_wall"]-1 <= wall <= clock["SQLite_last_request_wall"]:
                sizes[int(dp)][int(rows)] += 1
                by_active[int(dp)][int(running)] += 1
    assert all(sum(rows * count for rows, count in group.items()) == INPUT * (COUNT // 4) for group in sizes)
    return set(streams), {"prefill_rows_histogram_by_dp": sizes,
                          "prefill_batches_by_dp": [sum(group.values()) for group in sizes],
                          "running_at_prefill_by_dp": by_active, "client_phases_s": timing,
                          "wall_s": total, "output_tps": COUNT * OUTPUT / total,
                          "mean_ttft_s": mean(row[1] - row[0] for row in streams.values()),
                          "mean_post_first_s": mean(row[-1] - row[1] for row in streams.values()),
                          "details_sha256": phase["details_sha256"]}


def compare(narrow, wide, tools):
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["read_streams"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    a, left = report(narrow, reader, phases, NARROW)
    b, right = report(wide, reader, phases)
    assert a == b
    return {"scope": "Diagnostic comparison of matched steady warmup requests. Effective chunk and KV cap differ.",
            "narrow_kv_token_cap": 1100000, "wide_kv_token_cap": 800000, "matched_frozen_inputs": len(a),
            "narrow": left, "wide": right,
            "wide_minus_narrow_client_phase_s": {k: right["client_phases_s"][k] - left["client_phases_s"][k]
                                                  for k in left["client_phases_s"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("narrow", "wide", "tools"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
