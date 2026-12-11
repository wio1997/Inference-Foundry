"""Compare cold-64K shadow-gated control and corrected local-query plus compact return."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
import shlex

from audit_local_prefill_query_formal import QUALITY


GATE = re.compile(rb"TASK18_COMPACT_WO_A_GATE rank=(\d+) layer=(\d+) enabled=(True|False)")
HIT = re.compile(rb"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\n]*?\] TASK18_COMPACT_WO_A_HIT "
                 rb"rank=(\d+) layer=(\d+) hits=(\d+) rows=2048")


def activation(log, first, last):
    gate, counts = defaultdict(dict), defaultdict(set)
    for rank, layer, status in GATE.findall(log):
        rank, layer = int(rank), int(layer)
        assert 0 <= rank < 16 and 2 <= layer < 20
        assert rank not in gate[layer]
        gate[layer][rank] = status == b"True"
    for stamp, rank, layer, _ in HIT.findall(log):
        wall = datetime.strptime(stamp.decode(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        rank, layer = int(rank), int(layer)
        assert gate[layer][rank]
        if first <= wall and wall + 1 <= last:
            counts[layer].add(rank)
    return {"gate_by_layer_and_rank": dict(sorted(gate.items())),
            "formal_by_layer": {layer: sorted(ranks) for layer, ranks in sorted(counts.items())},
            "formal_layers_on_all_16_ranks": sorted(layer for layer, ranks in counts.items() if ranks == set(range(16)))}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(root, prior_pair, tools):
    assert (root / "run.exit").read_text().strip() == "0"
    assert (prior_pair / "pair.exit").read_text().strip() == "0"
    staged = Path((root / "pair.path").read_text().strip())
    trial, control = staged / "candidate", prior_pair / "candidate"
    proof = json.loads((staged / "compact-arm-proof.json").read_bytes())
    assert digest(trial / "launch.sh") == proof["candidate_launch_sha256"]
    for path, pin in proof["altered_sources"].items():
        assert digest(trial / path) == pin
    base_args, trial_args = (shlex.split((arm / "launch.sh").read_text()) for arm in (control, trial))
    assert base_args[-1] == trial_args[-1]
    flag = "SGLANG_TASK18_COMPACT_WO_A=1"
    assert flag not in base_args and trial_args.count(flag) == 1
    helpers = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    times = run_path(str(control / "runtime/analyze_stream_timeline.py"))["load_times"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    records, receipts, origins, metrics, windows = {}, {}, {}, {}, {}
    for name, stage in (("shadow_gated_resident", control), ("local_query_and_compact_return", trial)):
        assert (stage / "formal.exit").read_text().strip() == "0"
        assert digest(stage / "fixed-answer-65536.json") == QUALITY
        receipts[name] = helpers["accepted"](stage)
        requests, origins[name] = reader(receipts[name], times, 65536)
        records[name] = requests
        windows[name] = phases(requests)
        metrics[name] = helpers["latency"](receipts[name], sum(windows[name].values()))
    before, after = records.values()
    assert len(before) == 32 and before.keys() == after.keys()
    first_waves = [set(sorted(rec, key=lambda key: rec[key][0])[:16]) for rec in records.values()]
    phase, = (row for row in json.loads(receipts["local_query_and_compact_return"].read_bytes())["phase_checks"]
              if row["phase"] == "formal" and row["input_tokens"] == 65536)
    clock = phase["SQLite_timestamp_contract"]
    log = (trial / "runtime/baseline/sglang/server.log").read_bytes()
    return {"scope": "Same-host cold-64K corrected local-query plus compact WO_A versus shadow-gated resident WQ_B.",
            "matched_frozen_requests": len(before), "matched_first_wave_inputs": len(first_waves[0] & first_waves[1]),
            "metrics": metrics, "client_phase_seconds": windows, "accepted_sha256": origins,
            "fixed_answer_sha256": QUALITY, "compact_log_sha256": sha256(log).hexdigest(),
            "activation": activation(log, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior_pair", "tools"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
