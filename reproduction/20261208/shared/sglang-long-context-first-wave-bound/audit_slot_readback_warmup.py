"""Compare matching stable warmups and report sampled slot-readback activity."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean, median

from audit_c256_npu_seq_readback import PROFILES, counters


def audit(selected, candidate, tools, input_tokens):
    selected_sha, _ = PROFILES[input_tokens]
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["read_streams"]
    arms = {}
    for label, arm in (("selected", selected), ("slot_copy", candidate)):
        path, = (arm / "runtime/results/sglang").glob("*/accepted_phases.json")
        raw = path.read_bytes()
        accepted = sha256(raw).hexdigest()
        if label == "selected":
            assert accepted == selected_sha
        warm, = (p for p in json.loads(raw)["phase_checks"] if p["phase"] == "warmup")
        assert (warm["successful"], warm["input_tokens"], warm["output_tokens"], warm["max_concurrency"]) == (16, input_tokens, 1024, 16)
        assert warm["exact_actual_inputs_match_shared_dataset"] and not warm["steady_activity"]["observed_activity"]
        load = run_path(str(arm / "runtime/analyze_stream_timeline.py"))["load_times"]
        rows = reader(path.parent, warm, load, expected_count=16)
        arms[label] = (warm, rows, accepted)
    reference, old, _ = arms["selected"]
    measured, new, snapshot_sha = arms["slot_copy"]
    assert old.keys() == new.keys()
    deltas = [(new[key][1] - new[key][0]) - (old[key][1] - old[key][0]) for key in sorted(old)]
    window = measured["SQLite_timestamp_contract"]
    assert window["SQLite_contained_by_CLI_wall"]
    log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
    counts = counters(log, window["SQLite_first_request_wall"], window["SQLite_last_request_wall"])
    total = Counter()
    for recorded in counts["rank_deltas"].values():
        total.update(recorded)
    return {"scope": "Matching 16-request stable warmups on one host. Counters cover only changes bounded by two in-window log records.",
            "input_tokens": input_tokens, "matched_requests": len(old),
            "candidate_accepted_snapshot_sha256": snapshot_sha,
            "selected_details_sha256": reference["details_sha256"], "slot_copy_details_sha256": measured["details_sha256"],
            "selected_tps": reference["output_tokens_per_s"], "slot_copy_tps": measured["output_tokens_per_s"],
            "mean_ttft_delta_s": mean(deltas), "median_ttft_delta_s": median(deltas),
            "earlier_request_count": sum(value < 0 for value in deltas),
            "observed_counters": counts, "per_rank_aggregated_deltas": dict(total)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selected", "candidate", "tools"):
        parser.add_argument(key, type=Path)
    parser.add_argument("input_tokens", type=int, choices=tuple(PROFILES))
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
