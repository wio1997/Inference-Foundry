"""Compare xLLM's qualified cold 32K completion and process counters."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from zoneinfo import ZoneInfo


COUNTERS = (
    "scheduling_latency_seconds",
    "speculative_execution_latency_seconds_target",
    "speculative_execution_latency_seconds_draft",
)


def audit_arm(pair, option, reader, timezone):
    run = Path((pair / f"option-{option}-run.path").read_text().strip()).resolve(strict=True)
    raw = (run / "aisbench/formal_32768_validated.json").read_bytes()
    proof = json.loads(raw)
    formal = json.loads((pair / f"option-{option}-sqlite.json").read_bytes())["phases"]
    phase, = (p for p in formal if p["input_tokens"] == 32768 and p["phase"] == "formal")
    if (sha256(raw).hexdigest() != phase["accepted_request_receipt_sha256"]
            or not proof["steady_activity_passed"]
            or not proof["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
        raise ValueError("Expected the retained cold formal window")
    raw_log = (run / "rank-0.log").read_bytes()
    matched = reader["observations"](raw_log.decode(errors="replace"), proof["request"], proof["timing"], timezone)
    ends = sorted(row["end"] for row in phase["timestamps_s"])
    if len(matched) != len(ends):
        raise ValueError("Completion coverage differs")
    finish_delta = max(abs(server["finish_s"] - client) for server, client in zip(matched, ends))
    if finish_delta > .05:
        raise ValueError("Server and client completion boundaries differ")
    return {
        "formal_receipt_sha256": sha256(raw).hexdigest(),
        "rank_zero_log_sha256": sha256(raw_log).hexdigest(),
        "request_completions": reader["summarize"](matched),
        "max_sorted_finish_difference_s": finish_delta,
        "rank_zero_process_counter_delta": {key: proof["xllm_counters"]["delta"][key] for key in COUNTERS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("completion_reader", type=Path)
    parser.add_argument("--server-timezone", required=True)
    args = parser.parse_args()
    reader = run_path(str(args.completion_reader))
    timezone = ZoneInfo(args.server_timezone)
    print(json.dumps({
        "scope": "One accepted cold 32K same-host pair. Completion counts cover all requests. Process counters cover rank 0 and may include overlapping execution. Sorted completion timestamps bind the log window without matching individual requests.",
        "off": audit_arm(args.pair, 0, reader, timezone),
        "on": audit_arm(args.pair, 1, reader, timezone),
    }, indent=2))
