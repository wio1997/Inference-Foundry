"""Compare matched cold 32K outputs and associate completion counters by clock."""

import argparse
from datetime import timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sqlite3
from statistics import median

from audit_xllm_formal_request_speculation import completion_rows


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_arm(run, sqlite_receipt, load_times, max_clock_error):
    bench = run / "aisbench"
    validated = bench / "formal_32768_validated.json"
    proof = json.loads(validated.read_bytes())
    request, timing = proof["request"], proof["timing"]
    if (request["phase"], request["input_tokens"], request["successful"],
            request["output_tokens"], request["max_concurrency"]) != ("formal", 32768, 32, 1024, 16):
        raise ValueError("Expected a formal cold 32K C16 phase")
    if (not proof["steady_activity_passed"]
            or not proof["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
            or not request["exact_actual_inputs_match_shared_dataset"]
            or not timing["SQLite_contained_by_CLI_wall"]):
        raise ValueError("The phase does not meet the frozen workload or steady-state gates")
    independent, = (phase for phase in json.loads(sqlite_receipt.read_bytes())["phases"]
                    if phase["phase"] == "formal" and phase["input_tokens"] == 32768)
    if independent["accepted_request_receipt_sha256"] != file_digest(validated):
        raise ValueError("The independent receipt is for a different formal phase")

    raw_detail = (bench / request["details"]).read_bytes()
    if sha256(raw_detail).hexdigest() != request["details_sha256"]:
        raise ValueError("The details do not match the validated phase")
    details = [json.loads(line) for line in raw_detail.splitlines()]
    database, = {row["db_name"] for row in details}
    database = (bench / request["details"]).parent / "db_data" / database
    database_digest = file_digest(database)
    if independent["source_sha256"].get(str(database.relative_to(bench))) != database_digest:
        raise ValueError("The database does not match the independent receipt")
    streams = {}
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for row in details:
            if not row["success"] or (row["input_tokens"], row["output_tokens"]) != (32768, 1024):
                raise ValueError("Unexpected request result")
            key = sha256(row["input"].encode()).hexdigest()
            if key in streams:
                raise ValueError("Expected unique request payloads")
            points = load_times(connection, row["time_points"]["__db_ref__"])
            streams[key] = {"points": points, "output": row["prediction"]}
    if len(streams) != 32:
        raise ValueError("Incomplete client request coverage")
    origin = min(row["points"][0] for row in streams.values())
    after = max(row["points"][-1] for row in streams.values())
    if abs((after - origin) - independent["client_duration_s"]) > .001:
        raise ValueError("The stream duration differs from the independent receipt")

    log = run / "rank-0.log"
    rows = completion_rows(log, request, timing["SQLite_first_request_wall"],
                           timing["SQLite_last_request_wall"], timezone(timedelta(hours=8)))
    if len(rows) != 32:
        raise ValueError("Incomplete completion coverage")
    clock_errors = []
    used = set()
    for row in streams.values():
        finish = row["points"][-1] - origin
        decisions = [(i, abs(seconds - finish), counters) for i, (seconds, counters) in enumerate(rows)
                     if abs(seconds - finish) <= max_clock_error]
        if len(decisions) != 1:
            continue
        order, error, counters = decisions[0]
        if order in used:
            raise ValueError("One server completion matches multiple client requests")
        used.add(order)
        clock_errors.append(error)
        row["rounds"] = counters["speculative_verified_rounds"]
        row["accepted"] = counters["speculative_accepted_tokens"]
        row["proposed"] = counters["speculative_proposed_tokens"]
    return streams, {
        "unique_completion_matches": len(used),
        "max_finish_clock_error_s": max(clock_errors, default=None),
        "max_possible_finish_clock_error_s": max_clock_error,
        "formal_tps": independent["output_tokens_per_s"],
        "formal_duration_s": independent["client_duration_s"],
        "phase_receipt_sha256": file_digest(validated),
        "sqlite_digest": database_digest,
        "log_digest": file_digest(log),
    }


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def describe(first, second, details):
    if first.keys() != second.keys():
        raise ValueError("Actual request payloads differ")
    rows = []
    for key in sorted(first):
        a, b = first[key], second[key]
        pa, pb = a["points"], b["points"]
        rows.append({
            "input_sha256": key,
            "outputs_exact": a["output"] == b["output"],
            "common_output_prefix_chars": common_prefix(a["output"], b["output"]),
            "output_char_lengths": [len(a["output"]), len(b["output"])],
            "output_sha256": [sha256(row["output"].encode()).hexdigest() for row in (a, b)],
            "decode_elapsed_s": [points[-1] - points[1] for points in (pa, pb)],
            "sse_intervals": [len(points) - 2 for points in (pa, pb)],
            "verified_rounds": [row.get("rounds") for row in (a, b)],
            "accepted_and_proposed": [[row.get("accepted"), row.get("proposed")] for row in (a, b)],
        })
    paired = [row for row in rows if all(count is not None for count in row["verified_rounds"])]
    changed = [row for row in rows if not row["outputs_exact"]]
    return {
        "input_payloads_matched": len(rows),
        "completion_counters_matched_in_both": len(paired),
        "exact_outputs": len(rows) - len(changed),
        "differing_output_prefix_min_median_max_chars": [
            metric(row["common_output_prefix_chars"] for row in changed)
            for metric in (min, median, max)
        ] if changed else None,
        "median_decode_elapsed_change_s": median(row["decode_elapsed_s"][1] - row["decode_elapsed_s"][0] for row in rows),
        "paired_round_change": sum(row["verified_rounds"][1] - row["verified_rounds"][0] for row in paired),
        "paired_round_change_on_different_outputs": sum(
            row["verified_rounds"][1] - row["verified_rounds"][0] for row in paired if not row["outputs_exact"]
        ),
        "arms": details,
        "requests": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stream-reader", type=Path, required=True)
    cli.add_argument("--max-clock-error", type=float, required=True)
    cli.add_argument("--arm", action="append", nargs=3, metavar=("LABEL", "RUN", "SQLITE_RECEIPT"), required=True)
    args = cli.parse_args()
    load_times = run_path(str(args.stream_reader))["load_times"]
    arms = [(label, *read_arm(Path(run), Path(receipt), load_times, args.max_clock_error))
            for label, run, receipt in args.arm]
    _, original, original_record = arms[0]
    print(json.dumps({label: describe(original, streams, [original_record, record])
                      for label, streams, record in arms[1:]}, indent=2))
