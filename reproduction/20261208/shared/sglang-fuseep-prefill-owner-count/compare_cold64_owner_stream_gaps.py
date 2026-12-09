"""Compare merged client frames for measured SGLang owner-count recipes."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from runpy import run_path
from statistics import median
import json
import math
import re

PROFILES = {
    32768: (618.521008247063, {
        "previous": ("ef457c71969568f98e42dac40af016167ebd64d877087fb4ebad15c2f0fbabbc", 448.99983189608645),
        "owner_counts": ("0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c", 473.05954839020836),
    }),
    65536: (393.905068282827, {
        "previous": ("7d93edfbb4db6196e32b8758cba241f1ff05a36bfc5d9ad5045668f20443de3d", 350.76123408762965),
        "owner_counts": ("1c0b94fea90850c2881669a1b9c16b5d171eba4333182b6bbb90fcd1950598cb", 358.9147640002416),
    }),
    262144: (164.2437922518834, {
        "previous": ("1396e2c88ed356d927cd3a8e623c80f1f507c08e9573b9d70b0be1e1889352e8", 150.9603200084194),
        "owner_counts": ("211788b2dcdcdd08609ceae9a6e0c46d718635d50edc76879e15acd522ad6cac", 32768 / 236.0449758),
    }),
}
PREFILL = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?) DP(\d+) TP\d+ EP\d+ PID\d+\] "
                     r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")


def prefill_log_overlap(accepted, longest, profile):
    receipt = json.loads(accepted.read_bytes())
    formal, = (p for p in receipt["phase_checks"] if p["phase"] == "formal" and p["input_tokens"] == profile)
    timing = formal["SQLite_timestamp_contract"]
    first, last = (timing[k] for k in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    server = accepted.parents[3] / "baseline/sglang/server.log"
    events = []
    with server.open(errors="replace") as log:
        for line in log:
            match = PREFILL.search(line)
            if not match:
                continue
            stamp, rank, _, tokens, cached = match.groups()
            when = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()
            precision = 10 ** (-len(stamp.partition(".")[2]))
            if first <= when <= last:
                events.append({"seconds_from_client_start": when - first, "log_precision_seconds": precision, "dp_rank": int(rank),
                               "new_tokens": int(tokens), "cached_tokens": int(cached)})
    if not events:
        raise ValueError("No serving prefill logs matched the accepted formal client clock")
    return {
        "logged_new_tokens_by_dp": {dp: sum(e["new_tokens"] for e in events if e["dp_rank"] == dp)
                                    for dp in range(4)},
        "largest_gaps": [{**gap, "prefill_log_stamp_windows_overlapping_gap": [event for event in events
                          if event["seconds_from_client_start"] <= gap["to_seconds"]
                          and event["seconds_from_client_start"] + event["log_precision_seconds"] > gap["from_seconds"]]}
                         for gap in longest],
        "scope": "Prefill log stamps can overlap multiple client gaps at this resolution. This overlap does not measure device begin/end or unique batch attribution.",
    }


def metrics(accepted, source, read_formal, load_times, measure, profile):
    target_tps, sources = PROFILES[profile]
    expected_hash, expected_tps = sources[source]
    streams, digest = read_formal(accepted, load_times, profile)
    if digest != expected_hash:
        raise ValueError("The accepted windows do not match the selected comparison")
    result = measure(list(streams.values()), target_tps)
    if not math.isclose(result["formal_output_tps"], expected_tps, rel_tol=0.0, abs_tol=0.000001):
        raise ValueError("The merged client timers did not reproduce the accepted score")
    spans = [row[-1] - row[1] for row in streams.values()]
    first_delay = min(row[1] for row in streams.values()) - min(row[0] for row in streams.values())
    # Remove all future admission constraints but keep the observed stream spans,
    # earliest first token and the C16 limit. This is a lower bound, not a schedule.
    fixed_span_bound = first_delay + max(max(spans), sum(spans) / 16)
    return streams, {"accepted_receipt_sha256": digest, **result,
                     "fixed_span_and_first_token_wall_lower_bound_seconds": fixed_span_bound,
                     "prefill_log_overlap": prefill_log_overlap(accepted, result["largest_global_gaps"], profile)}


def compare(previous, owner_counts, read_formal, load_times, measure, profile=65536):
    a, before = metrics(previous, "previous", read_formal, load_times, measure, profile)
    b, after = metrics(owner_counts, "owner_counts", read_formal, load_times, measure, profile)
    if a.keys() != b.keys() or len(a) != 32:
        raise ValueError("Expected both runs to measure the same 32 inputs")
    wave_a = set(sorted(a, key=lambda key: a[key][0])[:16])
    wave_b = set(sorted(b, key=lambda key: b[key][0])[:16])
    tails = {}
    for title, rows in (("previous", a), ("owner_counts", b)):
        order = sorted(rows, key=lambda key: rows[key][-1])
        input_key = order[-1]
        tails[title] = {
            "input_sha256": input_key,
            "seconds_after_penultimate_completion": rows[input_key][-1] - rows[order[-2]][-1],
            "previous_post_first_seconds": a[input_key][-1] - a[input_key][1],
            "owner_counts_post_first_seconds": b[input_key][-1] - b[input_key][1],
        }
    return {
        "input_tokens": profile,
        "scope": "Same-host matched prompts and merged client frame times. Mixed-gap compression is a counterfactual, not a predicted speedup or an operator timing.",
        "matched_requests": len(a),
        "same_initial_wave_count": len(wave_a & wave_b),
        "post_first_median_delta_seconds": median((b[k][-1]-b[k][1]) - (a[k][-1]-a[k][1]) for k in a),
        "previous": before,
        "owner_counts": after,
        "terminal_inputs": tails,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "owner_counts", "stream_tools", "timeline", "gap_tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", default=65536, type=int, choices=tuple(PROFILES))
    args = parser.parse_args()
    result = compare(args.previous, args.owner_counts,
                     run_path(str(args.stream_tools))["formal"], run_path(str(args.timeline))["load_times"],
                     run_path(str(args.gap_tools))["measure"], args.profile)
    print(json.dumps(result, indent=2))
