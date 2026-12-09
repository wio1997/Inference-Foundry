"""Join actual DP Prefill selections to the cold 32K first-token probe."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


SELECTION = re.compile(
    r"\[cold32_prefill_trace\] event=selected rid=(\S+) dp=(\d+) "
    r"kv_tokens=(\d+) selected_tokens=(\d+)"
)


def audit(receipt, lines):
    probes = set(receipt["api_token_evidence"])
    if len(probes) != 8 or receipt["server_verified_rounds"] != dict.fromkeys(probes, 0):
        raise ValueError("Expected eight completed probes with zero recorded Verify rounds")

    completions = {}
    selections = defaultdict(list)
    for line in lines:
        match = SELECTION.search(line)
        if match:
            internal, dp, cached, selected = match.groups()
            selections[internal].append((int(dp), int(cached), int(selected)))
        if "request.cpp:" not in line or "x-request-id: task18-prefix-" not in line:
            continue
        fields = dict(field.partition(": ")[::2] for field in line.split("] ", 1)[1].split(", "))
        external = fields.get("x-request-id")
        if external not in probes:
            continue
        if external in completions:
            raise ValueError(f"Duplicate completion for {external}")
        completions[external] = fields["request_id"]

    if set(completions) != probes or len(set(completions.values())) != len(probes):
        raise ValueError("Expected a unique internal request ID for each completed probe")

    observed = {}
    for external, internal in completions.items():
        rows = selections[internal]
        groups = {dp for dp, _, _ in rows}
        if (not rows or rows[0][1] != 0 or sum(row[2] for row in rows) != 32768
                or len(groups) != 1 or not groups <= {0, 1, 2, 3}):
            raise ValueError(f"Missing or inconsistent Prefill selections for {external}")
        observed[external] = {"dp_rank": groups.pop(), "chunks": [row[2] for row in rows]}

    pairs = []
    for digest, row in receipt["c1"].items():
        first, second = (observed[external] for external in row["request_ids"])
        pairs.append({"input_sha256": digest, "trials": [first, second],
                      "decoded_text_matches": row["exact"],
                      "dp_rank_matches": first["dp_rank"] == second["dp_rank"]})
    if len(pairs) != 4:
        raise ValueError("Expected four repeated input pairs")
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    raw = (args.run / "one-token-c1-verified.json").read_bytes()
    log = (args.run / "rank-0.log").read_bytes()
    payload = {"scope": "Cold 32K C1 first-token diagnostic with original Prefill. Not a score.",
               "first_token_probe_sha256": sha256(raw).hexdigest(),
               "scheduler_log_sha256": sha256(log).hexdigest(),
               "pairs": audit(json.loads(raw), log.decode(errors="replace").splitlines())}
    print(json.dumps(payload, indent=2))
