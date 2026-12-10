"""Compare matched Verify work, scheduler waits, and observed output time."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sqlite3
from statistics import mean, median


def read_arm(job, arm):
    stage = Path((job / f"{arm}.path").read_text().strip())
    summary_path = job / f"{arm}.verify.json"
    summary = json.loads(summary_path.read_bytes())
    assert summary["arm"] == arm and summary["request_count"] == 32
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    raw = accepted.read_bytes()
    assert sha256(raw).hexdigest() == summary["accepted_sha256"]
    phase, = (row for row in json.loads(raw)["phase_checks"] if row["phase"] == "formal")
    detail = accepted.parent / phase["details"]
    source = detail.read_bytes()
    assert sha256(source).hexdigest() == phase["details_sha256"]
    read_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    counters = {row["input_sha256"]: row for row in summary["requests"]}
    with ExitStack() as resources:
        databases = {}
        for request in map(json.loads, source.splitlines()):
            db = request["db_name"]
            assert Path(db).name == db
            if db not in databases:
                uri = (detail.parent / "db_data" / db).resolve(strict=True).as_uri()
                databases[db] = resources.enter_context(
                    closing(sqlite3.connect(uri + "?mode=ro", uri=True))
                )
            times = read_times(databases[db], request["time_points"]["__db_ref__"])
            digest = sha256(request["input"].encode()).hexdigest()
            row = counters[digest]
            assert row["data_id"] == request["data_id"] and "client_submit_s" not in row
            assert request["success"] and request["output_tokens"] == 1024
            row.update(client_submit_s=times[0], client_ttft_s=times[1] - times[0],
                       client_post_first_s=times[-1] - times[1])
    first_wave = set(sorted(counters, key=lambda key: counters[key]["client_submit_s"])[:16])
    assert len(counters) == 32 and all("client_submit_s" in v for v in counters.values())
    return counters, first_wave, sha256(summary_path.read_bytes()).hexdigest()


def compare_request(before, after):
    old_rounds, new_rounds = before["verify_rounds"], after["verify_rounds"]
    old_time, new_time = before["client_post_first_s"], after["client_post_first_s"]
    old_ratio, new_ratio = old_time / old_rounds, new_time / new_rounds
    # Split the observed product change evenly across the two possible orders.
    work_term = (new_rounds - old_rounds) * (old_ratio + new_ratio) / 2
    time_term = (new_ratio - old_ratio) * (old_rounds + new_rounds) / 2
    assert abs(new_time - old_time - work_term - time_term) < 1e-9
    return {
        "data_id": before["data_id"], "dp_changed": before["dp_rank"] != after["dp_rank"],
        "verify_round_delta": new_rounds - old_rounds,
        "queue_delta_s": after["scheduler_queue_s"] - before["scheduler_queue_s"],
        "prefill_elapsed_delta_s": after["forward_to_prefill_finished_s"] -
                                   before["forward_to_prefill_finished_s"],
        "client_ttft_delta_s": after["client_ttft_s"] - before["client_ttft_s"],
        "client_post_first_delta_s": new_time - old_time,
        "count_term_s": work_term, "observed_time_per_round_term_s": time_term,
    }


def summarize(rows):
    numeric = ("verify_round_delta", "queue_delta_s", "prefill_elapsed_delta_s",
               "client_ttft_delta_s", "client_post_first_delta_s", "count_term_s",
               "observed_time_per_round_term_s")
    return {
        "requests": len(rows), "dp_changed": sum(row["dp_changed"] for row in rows),
        "median": {key: median(row[key] for row in rows) for key in numeric},
        "mean": {key: mean(row[key] for row in rows) for key in numeric},
        "counts": {
            key: dict(Counter("positive" if row[key] > 0 else "nonpositive" for row in rows))
            for key in numeric
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    a, first_a, sha_a = read_arm(args.job, "control")
    b, first_b, sha_b = read_arm(args.job, "dynamic")
    assert a.keys() == b.keys() and first_a == first_b
    assert all(a[key]["data_id"] == b[key]["data_id"] for key in a)
    partitions = [(set(first_a), "first_wave"), (a.keys() - first_a, "refill")]
    print(json.dumps({
        "scope": "Matched-request diagnostic. Time per Verify is derived from "
                 "client post-first duration, including waits and overlap.",
        "arm_counter_report_sha256": {"control": sha_a, "dynamic": sha_b},
        "cohorts": {
            title: summarize([compare_request(a[key], b[key]) for key in sorted(keys)])
            for keys, title in partitions
        },
        "verify_totals": {name: sum(row["verify_rounds"] for row in arm.values())
                          for name, arm in (("control", a), ("dynamic", b))},
    }, indent=2))


if __name__ == "__main__":
    main()
