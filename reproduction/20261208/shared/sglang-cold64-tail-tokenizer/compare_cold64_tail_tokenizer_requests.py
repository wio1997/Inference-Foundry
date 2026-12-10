"""Compare frozen-input client timings after changing cold-64K tokenization."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sqlite3
from statistics import mean, median


def read(stage):
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    raw = accepted.read_bytes()
    phase, = (row for row in json.loads(raw)["phase_checks"] if row["phase"] == "formal")
    assert (phase["input_tokens"], phase["output_tokens"], phase["successful"]) == (65536, 1024, 32)
    assert phase["exact_actual_inputs_match_shared_dataset"]
    assert not phase["steady_activity"]["observed_activity"]
    detail = accepted.parent / phase["details"]
    detail_raw = detail.read_bytes()
    assert sha256(detail_raw).hexdigest() == phase["details_sha256"]
    load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    retained = {}
    with ExitStack() as resources:
        databases = {}
        for request in map(json.loads, detail_raw.splitlines()):
            assert request["success"]
            assert (request["input_tokens"], request["output_tokens"]) == (65536, 1024)
            db = request["db_name"]
            assert Path(db).name == db
            if db not in databases:
                database_uri = (detail.parent / "db_data" / db).resolve(strict=True).as_uri()
                databases[db] = resources.enter_context(
                    closing(sqlite3.connect(database_uri + "?mode=ro", uri=True))
                )
            x = load_times(databases[db], request["time_points"]["__db_ref__"])
            assert len(x) >= 3 and x[0] <= x[1] <= x[-1]
            key = sha256(request["input"].encode()).hexdigest()
            assert key not in retained
            retained[key] = {
                "id": request["data_id"], "start": x[0],
                "ttft_s": x[1] - x[0], "post_first_s": x[-1] - x[1],
                "response": sha256(request["prediction"].encode()).hexdigest(),
            }
    assert len(retained) == 32
    order = sorted(retained, key=lambda key: retained[key]["start"])
    return retained, set(order[:16]), sha256(raw).hexdigest()


def summarize(keys, control, candidate):
    equal = sum(control[k]["response"] == candidate[k]["response"] for k in keys)
    metrics = {}
    for field in ("ttft_s", "post_first_s"):
        deltas = [candidate[k][field] - control[k][field] for k in keys]
        metrics[field] = {
            "mean_delta": mean(deltas), "median_delta": median(deltas),
            "min_delta": min(deltas), "max_delta": max(deltas),
            "more_than_one_second_slower": sum(value > 1 for value in deltas),
        }
    return {"requests": len(keys), "same_sampled_text_count": equal, **metrics}


def compare(control, candidate, route_pair):
    before, original_first, control_digest = read(control)
    after, candidate_first, candidate_digest = read(candidate)
    paired = json.loads(route_pair.read_bytes())
    assert control_digest == paired["baseline"]["accepted_phases_sha256"]
    assert candidate_digest == paired["dynamic_batch_tokenizer"]["accepted_phases_sha256"]
    assert before.keys() == after.keys()
    assert all(before[k]["id"] == after[k]["id"] for k in before)
    assert original_first == candidate_first
    refill = sorted(before.keys() - original_first)
    first = sorted(original_first)
    return {
        "scope": "Same frozen request keys and fixed 1024-token output. "
                 "Free-generation text equality is separate from the fixed answer check.",
        "accepted_sha256": {"control": control_digest, "candidate": candidate_digest},
        "route_pair_sha256": sha256(route_pair.read_bytes()).hexdigest(),
        "matched_frozen_inputs": len(before),
        "first_wave": summarize(first, before, after),
        "refill": summarize(refill, before, after),
        "direction_counts": {
            field: dict(Counter("later" if after[k][field] > before[k][field] else "earlier_or_equal"
                                for k in before))
            for field in ("ttft_s", "post_first_s")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "route_pair"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
