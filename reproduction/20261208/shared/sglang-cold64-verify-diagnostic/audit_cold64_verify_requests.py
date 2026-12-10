"""Join cold-64K AISBench inputs to captured terminal scheduler counters."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


MARK = "TASK18_FINISHED_VERIFY "
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"


def audit(stage, arm):
    assert (stage / "formal.exit").read_text().strip() == "0"
    assert sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    source = accepted.read_bytes()
    report = json.loads(source)
    phases = {row["phase"]: row for row in report["phase_checks"]}
    assert set(phases) == {"warmup", "formal"}
    for name, count in {"warmup": 16, "formal": 32}.items():
        row = phases[name]
        assert (row["input_tokens"], row["successful"], row["output_tokens"]) == (65536, count, 1024)
        assert row["max_concurrency"] == 16 and row["exact_actual_inputs_match_shared_dataset"]
        assert not row["steady_activity"]["observed_activity"]
    phase = phases["formal"]
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]

    details_raw = (accepted.parent / phase["details"]).read_bytes()
    assert sha256(details_raw).hexdigest() == phase["details_sha256"]
    details = [json.loads(line) for line in details_raw.splitlines()]
    key_by_id = {sha256(row["input"].encode()).hexdigest(): row["data_id"] for row in details}
    assert len(details) == len(key_by_id) == 32

    log = stage / "runtime/baseline/sglang/server.log"
    terminal = defaultdict(list)
    with log.open(errors="replace") as stream:
        for line in stream:
            if MARK in line:
                row = json.loads(line.split(MARK, 1)[1])
                if row["input_sha256"] in key_by_id and first <= row["request_finished_ts"] <= last:
                    terminal[row["input_sha256"]].append(row)
    assert set(terminal) == set(key_by_id) and all(len(rows) == 1 for rows in terminal.values())

    route_log = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
    routes = [r for r in map(json.loads, route_log.splitlines()) if first <= r["wall"] <= last]
    route_by_rid = {route["rid"]: route for route in routes}
    assert len(routes) == len(route_by_rid) == 32

    retained = []
    for key, candidates in terminal.items():
        row, = candidates
        receipt = route_by_rid[row["id"]]
        assert row["prompt_tokens"] == 65536 and row["completion_tokens"] == 1024
        verify = row["spec_verify_ct"]
        offered = row["spec_num_proposed_drafts"]
        accepted_drafts = row["spec_num_correct_drafts"]
        assert verify > 0 and offered == 4 * verify and 0 <= accepted_drafts <= offered
        histogram = row["spec_correct_drafts_histogram"]
        assert sum(histogram) == verify
        assert sum(accepted * count for accepted, count in enumerate(histogram)) == accepted_drafts
        assert row["request_received_ts"] <= row["request_finished_ts"]
        forward, finished = row["forward_entry_time"], row["prefill_finished_time"]
        assert forward is not None and finished is not None
        assert row["request_received_ts"] <= forward <= finished <= row["request_finished_ts"] + 0.001
        assert row["queue_time"] >= 0
        retained.append({
            "data_id": key_by_id[key], "input_sha256": key, "dp_rank": receipt["selected"],
            "route_elapsed_s": receipt["wall"] - first, "first_token_latency_s": row["first_token_latency"],
            "forward_to_prefill_finished_s": finished - forward, "scheduler_queue_s": row["queue_time"],
            "verify_rounds": verify, "proposed_drafts": offered, "accepted_drafts": accepted_drafts,
            "committed_output_per_verify": 1024 / verify, "draft_histogram": histogram,
            "observed_retractions": row["num_retractions"],
        })
    retained.sort(key=lambda row: row["data_id"])
    metrics, = report["formal_metrics"]
    return {
        "scope": "Diagnostic with native metrics enabled. Terminal Verify counts are per request.",
        "arm": arm, "accepted_sha256": sha256(source).hexdigest(),
        "route_sha256": sha256(route_log).hexdigest(), "fixed_answer_sha256": QUALITY,
        "request_count": len(retained), "formal_metrics_diagnostic": metrics,
        "total_verify": sum(row["verify_rounds"] for row in retained),
        "total_proposed_drafts": sum(row["proposed_drafts"] for row in retained),
        "total_accepted_drafts": sum(row["accepted_drafts"] for row in retained),
        "median_queue_s": median(row["scheduler_queue_s"] for row in retained),
        "median_prefill_elapsed_s": median(row["forward_to_prefill_finished_s"] for row in retained),
        "requests": retained,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--arm", choices=("control", "dynamic"), required=True)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
