"""Compare four DeepInfer DP groups at shared native steps during formal 32K."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from summarize_deepinfer_32k_decode import ROW


COUNTS = re.compile(r"\b(running|pending|chunked|num_batched_tokens) (\d+)")
LEADERS = {0, 4, 8, 12}
SLOTS_PER_GROUP = 4


def summarize(run):
    log = (run / "engine.log").read_bytes()
    validated = json.loads((run / "aisbench/formal_32768_validated.json").read_text())
    request = validated["request"]
    assert validated["steady_activity_passed"] and request["exact_actual_inputs_match_shared_dataset"]
    assert (request["input_tokens"], request["successful"], request["output_tokens"],
            request["max_concurrency"]) == (32768, 32, 1024, 16)
    first = validated["timing"]["SQLite_first_request_wall"]
    last = validated["timing"]["SQLite_last_request_wall"]
    year = datetime.fromtimestamp(first, timezone.utc).year
    groups = defaultdict(dict)
    for line in log.decode(errors="replace").splitlines():
        match = ROW.fullmatch(line)
        if not match:
            continue
        timestamp, rank, step, kind, detail = match.groups()
        rank = int(rank)
        if rank not in LEADERS or kind != "stats":
            continue
        moment = datetime.strptime(f"{year}-{timestamp}", "%Y-%m-%d %H:%M:%S")
        wall = moment.replace(tzinfo=timezone.utc).timestamp()
        if not first <= wall < last - 1:
            continue
        counts = {key: int(value) for key, value in COUNTS.findall(detail)}
        if len(counts) == 4:
            groups[int(step)][rank] = counts

    samples = {step: groups[step] for step in sorted(groups) if groups[step].keys() == LEADERS}
    assert samples
    opportunities = []
    for step, states in samples.items():
        underfilled = any(data["running"] < SLOTS_PER_GROUP and not data["pending"] and not data["chunked"]
                          for data in states.values())
        queued = any(data["running"] == SLOTS_PER_GROUP and data["pending"] > 0 for data in states.values())
        if underfilled and queued:
            opportunities.append(step)
    return {
        "engine_log_sha256": hashlib.sha256(log).hexdigest(),
        "details_sha256": validated["detail_sha256"],
        "sample_count": len(samples),
        "underfill_with_queued_other_group": opportunities,
        "counts": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock_trace", type=Path)
    parser.add_argument("head32", type=Path)
    args = parser.parse_args()
    print(json.dumps({
        "stock-attention-forward-mode-diagnostic": summarize(args.stock_trace),
        "normalize-once-head32": summarize(args.head32),
    }))


if __name__ == "__main__":
    main()
