"""Audit DP batch logs against the accepted client window."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


BATCH = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP(\d+) EP\d+ PID\d+\] "
    r"(Decode|Prefill) batch, (.*)$"
)


def audit(stage, input_tokens, accepted_phase=None):
    results = stage / "runtime/results/sglang"
    if accepted_phase is None:
        accepted, = results.glob("*/accepted_phases.json")
    else:
        accepted = accepted_phase.resolve(strict=True)
        accepted.relative_to(results.resolve(strict=True))
    raw = accepted.read_bytes()
    phase, = (p for p in json.loads(raw)["phase_checks"]
              if p["phase"] == "formal" and p["input_tokens"] == input_tokens)
    if (phase["successful"], phase["output_tokens"], phase["max_concurrency"]) != (32, 1024, 16):
        raise ValueError("Expected 32 fully scored requests at C16")
    if not phase["exact_actual_inputs_match_shared_dataset"] or phase["steady_activity"]["observed_activity"]:
        raise ValueError("The formal window must match the workload and show no compilation")
    timing = phase["SQLite_timestamp_contract"]
    if not timing["SQLite_contained_by_CLI_wall"]:
        raise ValueError("The SQLite window must fit in the admitted run")
    begin, end = timing["SQLite_first_request_wall"], timing["SQLite_last_request_wall"]

    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    prefill, decode = defaultdict(list), defaultdict(list)
    for line in log.decode(errors="replace").splitlines():
        item = BATCH.match(line)
        if item is None:
            continue
        stamp, dp, tp, mode, body = item.groups()
        instant = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()
        if not (begin <= instant and instant + 1 <= end):
            continue
        if int(tp) != 4 * int(dp):
            raise ValueError("Expected batch logs from the four attention group leaders")
        fields = dict(part.partition(": ")[::2] for part in body.split(", "))
        if mode == "Prefill":
            prefill[dp].append((instant - begin, int(fields["#new-token"]), int(fields["#cached-token"]),
                                float(fields["input throughput (token/s)"])))
        else:
            decode[dp].append((int(fields["#running-req"]), float(fields["accept len"]),
                                fields["npu graph"] == "True"))
    if set(prefill) != set("0123") or set(decode) != set("0123"):
        raise ValueError("The formal window must cover all four attention DP groups")

    def summarize(dp):
        p, d = prefill[dp], decode[dp]
        return {
            "first_prefill_log_s": p[0][0],
            "last_prefill_log_s": p[-1][0],
            "prefill_batches_in_log": len(p),
            "new_prefill_tokens_in_log": sum(row[1] for row in p),
            "cached_prefill_tokens_in_log": sum(row[2] for row in p),
            "median_reported_prefill_rate": median(row[3] for row in p),
            "decode_samples": len(d),
            "decode_graph_samples": sum(row[2] for row in d),
            "median_active_decode_requests": median(row[0] for row in d),
            "median_reported_accepted_length": median(row[1] for row in d),
        }
    groups = {f"dp{dp}": summarize(dp) for dp in "0123"}
    return {
        "input_tokens": input_tokens,
        "source_accepted_phases_sha256": sha256(raw).hexdigest(),
        "source_server_log_sha256": sha256(log).hexdigest(),
        "clock_scope": "Server log whole UTC seconds completely inside the accepted client window.",
        "limits": "Decode rows are periodic samples. Prefill timestamps are log events, not device-kernel intervals. Rates and accepted lengths are reported by the scheduler.",
        "last_prefill_log_s": max(row["last_prefill_log_s"] for row in groups.values()),
        "total_new_prefill_tokens_in_log": sum(row["new_prefill_tokens_in_log"] for row in groups.values()),
        "groups": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--input-tokens", type=int, required=True)
    parser.add_argument("--control-accepted", type=Path)
    parser.add_argument("--candidate-accepted", type=Path)
    args = parser.parse_args()
    print(json.dumps({
        "native": audit(args.control, args.input_tokens, args.control_accepted),
        "scoped": audit(args.candidate, args.input_tokens, args.candidate_accepted),
    }, indent=2))
