"""Join anonymous xLLM API completion counters to a formal AISBench window."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


COMPLETION = re.compile(r"^[IWEF](\d{8} \d\d:\d\d:\d\d\.\d+) \d+ request\.cpp:\d+\] (.+)$")
FIELDS = (
    "prompt_tokens", "generated_tokens", "max_tokens", "num_prefix_cache_tokens",
    "speculative_accepted_tokens", "speculative_proposed_tokens", "speculative_verified_rounds",
)


def completion_rows(log, request, start, stop, log_timezone):
    rows = []
    request_ids = set()
    with log.open() as stream:
        for line in stream:
            if "speculative_accepted_tokens:" not in line:
                continue
            match = COMPLETION.match(line)
            if match is None:
                continue
            stamp = datetime.strptime(match[1], "%Y%m%d %H:%M:%S.%f").replace(tzinfo=log_timezone)
            ended = stamp.timestamp()
            if not start <= ended <= stop:
                continue
            fields = dict(field.partition(": ")[::2] for field in match[2].split(", "))
            if (fields.get("prompt_tokens"), fields.get("max_tokens")) != (
                str(request["input_tokens"]), str(request["output_tokens"])
            ):
                continue
            row = {key: int(fields[key]) for key in FIELDS}
            if (fields.get("finish_reason") != "length"
                    or row["generated_tokens"] != request["output_tokens"]
                    or row["num_prefix_cache_tokens"] != 0):
                raise ValueError("Unexpected output or prefix cache result in the scored phase")
            if not fields.get("request_id") or fields["request_id"] in request_ids:
                raise ValueError("Missing or repeated completion record")
            request_ids.add(fields["request_id"])
            rows.append((ended - start, row))
    return sorted(rows, key=lambda item: item[0])


def audit(log, phase_path, sqlite_receipt, utc_offset_minutes):
    raw = phase_path.read_bytes()
    phase = json.loads(raw)
    request, timing = phase["request"], phase["timing"]
    if (request["phase"] != "formal" or not phase["steady_activity_passed"]
            or not phase["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
            or not timing["SQLite_contained_by_CLI_wall"]):
        raise ValueError("Expected a qualified formal cold window")
    native = json.loads(sqlite_receipt.read_bytes())
    independent, = (p for p in native["phases"] if p["phase"] == "formal"
                    and p["input_tokens"] == request["input_tokens"])
    phase_hash = sha256(raw).hexdigest()
    if independent["accepted_request_receipt_sha256"] != phase_hash:
        raise ValueError("The independent SQLite receipt names a different phase")

    start = timing["SQLite_first_request_wall"]
    stop = timing["SQLite_last_request_wall"]
    clock = timezone(timedelta(minutes=utc_offset_minutes))
    rows = completion_rows(log, request, start, stop, clock)
    client_ends = sorted(row["end"] for row in independent["timestamps_s"])
    if len(rows) != request["successful"] or len(rows) != len(client_ends):
        raise ValueError("Incomplete API completion coverage")
    max_gap = max(abs(ended - client) for (ended, _), client in zip(rows, client_ends))
    if max_gap > 0.1:
        raise ValueError("The sorted API and client completion times disagree")

    accepted = proposed = rounds = 0
    fractions = []
    anonymous = []
    for ended, row in rows:
        a = row["speculative_accepted_tokens"]
        p = row["speculative_proposed_tokens"]
        r = row["speculative_verified_rounds"]
        if r <= 0 or p != 4 * r or not 0 <= a <= p:
            raise ValueError("Expected four proposals per verified round")
        accepted += a
        proposed += p
        rounds += r
        fractions.append(a / p)
        anonymous.append({"end_s": ended, "accepted": a, "proposed": p, "verified_rounds": r})
    return {
        "scope": "API completion summaries in the formal client window. Counts cover the completed requests and may include draft acceptance on the final round.",
        "input_tokens": request["input_tokens"],
        "output_tokens_per_request": request["output_tokens"],
        "formal_requests": len(rows),
        "max_sorted_completion_clock_gap_s": max_gap,
        "phase_receipt_sha256": phase_hash,
        "sqlite_receipt_sha256": sha256(sqlite_receipt.read_bytes()).hexdigest(),
        "api_log_sha256": sha256(log.read_bytes()).hexdigest(),
        "accepted": accepted,
        "proposed": proposed,
        "verified_rounds": rounds,
        "accepted_proposal_fraction": accepted / proposed,
        "per_request_fraction_min_median_max": [min(fractions), median(fractions), max(fractions)],
        "completed_requests": anonymous,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("phase", type=Path)
    parser.add_argument("sqlite_receipt", type=Path)
    parser.add_argument("--log-utc-offset-minutes", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.log, args.phase, args.sqlite_receipt, args.log_utc_offset_minutes), indent=2))
