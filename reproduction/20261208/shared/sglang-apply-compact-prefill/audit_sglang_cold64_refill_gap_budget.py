"""Replay the admitted cold-64K request timings before and after the first refill."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def audit(stage, evidence_tools, gap_model, expected_sha):
    assert (stage / "formal.exit").read_text().strip() == "0"
    contracts = run_path(str(evidence_tools / "audit_cold64_prefill_overlap_pair.py"))
    receipt = contracts["accepted"](stage)
    raw_receipt = receipt.read_bytes()
    assert sha256(raw_receipt).hexdigest() == expected_sha
    reader = run_path(str(evidence_tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    raw, digest = reader(receipt, timeline, 65536)
    assert digest == expected_sha and len(raw) == 32
    assert all(len(row) >= 2 and list(row) == sorted(row) for row in raw.values())
    origin = min(row[0] for row in raw.values())
    requests = [tuple(timestamp - origin for timestamp in row) for row in raw.values()]
    refill = sorted(row[0] for row in requests)[16]
    model = run_path(str(gap_model))
    gaps = model["mixed_gaps"](requests)
    global_cap = max((end - begin for begin, end, _ in gaps), default=0.0)
    targets = contracts["TARGETS"]
    reference = next(row for row in json.loads(raw_receipt)["formal_metrics"] if row["input_tokens"] == 65536)

    def replay(intervals, cap):
        row = model["calculate"](requests, intervals, cap)
        flags = {key: (row[key] >= limit if key == "output_tps" else row[key] <= limit)
                 for key, limit in targets.items()}
        return {**row, "passed": flags}

    observed = replay(gaps, global_cap)
    assert abs(observed["output_tps"] - reference["aggregate_output_tokens_per_s"]) < .001
    assert all(abs(observed[key] - reference[key]) < .051 for key in targets if key != "output_tps")
    intervals = {
        "entire_formal": gaps,
        "before_first_refill": [(start, min(end, refill), mixed) for start, end, mixed in gaps if mixed < refill],
        "after_first_refill": [(start, end, max(mixed, refill)) for start, end, mixed in gaps if end > refill],
    }
    budgets = {}
    for label, group in intervals.items():
        cap = model["find_cap"](lambda value: all(replay(group, value)["passed"].values()), global_cap)
        budgets[label] = {"largest_cap_meeting_all": None if cap is None else {"cap_s": cap, **replay(group, cap)},
                          "all_eligible_silence_removed": replay(group, 0.0)}
    return {"scope": "Fixed-order client replay. Shrinks only observed no-frame intervals while requests are mixed.",
            "accepted_sha256": digest, "first_refill_submit_s": refill, "targets": targets,
            "observed": observed, "budgets": budgets}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "evidence_tools", "gap_model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("expected_sha")
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
