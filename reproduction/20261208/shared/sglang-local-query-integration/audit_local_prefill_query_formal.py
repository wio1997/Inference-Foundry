"""Bind local query activation to the frozen cold-64K formal window."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


CONTROL = "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
HIT = re.compile(rb"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\n]*?\] TASK18_LOCAL_QUERY_HIT rank=(\d+) layer=(\d+) hits=(\d+) rows=2048")
REPLICA = re.compile(rb"TASK18_LOCAL_QUERY_REPLICA rank=(\d+) layer=(\d+) equal=(True|False)")


def activation(log, first, last):
    counted, checks = defaultdict(set), defaultdict(dict)
    for rank, layer, status in REPLICA.findall(log):
        rank, layer = int(rank), int(layer)
        assert rank not in checks[layer]
        checks[layer][rank] = status == b"True"
    for stamp, rank, layer, _ in HIT.findall(log):
        wall = datetime.strptime(stamp.decode(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        if first <= wall and wall + 1 <= last:
            rank, layer = int(rank), int(layer)
            assert checks[layer][rank]
            counted[layer].add(rank)
    assert all(2 <= layer < 20 for layer in checks)
    return {
        "replica_gate_by_layer_and_rank": dict(sorted(checks.items())),
        "formal_activation_by_layer": {layer: sorted(ranks) for layer, ranks in sorted(counted.items())},
        "layers_observed_on_all_16_ranks_in_score_window": sorted(layer for layer, ranks in counted.items()
                                                                 if ranks == set(range(16))),
        "window_scope": "Only complete UTC seconds inside the frozen SQLite formal window.",
    }


def audit(job, control, tools):
    stage = Path((job / "candidate.path").read_text().strip())
    assert (stage / "formal.exit").read_text().strip() == "0"
    proven = json.loads((job / "launch-contrast.json").read_bytes())
    assert proven["feature_flag"] == "SGLANG_TASK18_LOCAL_PREFILL_QUERY=1"
    assert proven["serving_arguments_unchanged"]
    for path, digest in proven["altered_sources"].items():
        assert sha256((stage / path).read_bytes()).hexdigest() == digest
    for arm in (stage, control):
        assert sha256((arm / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
    contracts = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    current, optimized = (contracts["accepted"](arm) for arm in (control, stage))
    before, before_sha = formal(current, times, 65536)
    after, after_sha = formal(optimized, times, 65536)
    assert before_sha == CONTROL and before.keys() == after.keys()
    waves = [set(sorted(rows, key=lambda key: rows[key][0])[:16]) for rows in (before, after)]
    assert waves[0] == waves[1]
    metrics, windows = {}, {}
    for label, receipt, rows in (("control", current, before), ("candidate", optimized, after)):
        windows[label] = phases(rows)
        metrics[label] = contracts["latency"](receipt, sum(windows[label].values()))
    passes = {key: (metrics["candidate"][key] >= threshold if key == "output_tps"
                    else metrics["candidate"][key] <= threshold)
              for key, threshold in contracts["TARGETS"].items()}
    phase, = (p for p in json.loads(optimized.read_bytes())["phase_checks"] if p["phase"] == "formal")
    clock = phase["SQLite_timestamp_contract"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    hits = activation(log, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])
    return {"control_accepted_sha256": before_sha, "candidate_accepted_sha256": after_sha,
            "server_log_sha256": sha256(log).hexdigest(), "matched_frozen_requests": len(after),
            "fixed_answer_sha256": QUALITY, "activation": hits, "metrics": metrics, "candidate_pass": passes,
            "targets": contracts["TARGETS"], "client_phase_seconds": windows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "control", "tools"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
