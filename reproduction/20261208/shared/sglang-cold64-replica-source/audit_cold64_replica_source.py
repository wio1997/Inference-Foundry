"""Validate observed send and receive counts and calculate same-DP replica capacity."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shlex
from statistics import median

from plan_existing_replica_balance import rebalance


def audit(job):
    if (job / "run.exit").read_text().strip() != "0":
        raise ValueError("Expected complete cold-64K capture and fixed-answer validation")
    candidate = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    candidate.relative_to(job)
    args = shlex.split((candidate / "launch.sh").read_text())
    launch = shlex.split(args[-1])
    mapping = Path(launch[launch.index("--init-expert-location") + 1]).relative_to("/task")
    raw_placement = (candidate / "runtime" / mapping).read_bytes()
    layers = json.loads(raw_placement)["physical_to_logical_map"]
    raw_capture = candidate / "runtime/fuseep-rank-skew"
    cohorts = defaultdict(dict)
    hashes = {}
    for rank in range(16):
        file = raw_capture / f"rank-{rank:02}.jsonl"
        raw = file.read_bytes()
        hashes[file.name] = sha256(raw).hexdigest()
        for line in raw.splitlines():
            row = json.loads(line)
            key = row["ordinal"], row["layer"]
            if row["rank"] != rank or rank in cohorts[key]:
                raise ValueError("Invalid rank count record")
            cohorts[key][rank] = row

    samples, partial = [], []
    for (ordinal, layer), cohort in sorted(cohorts.items()):
        if len(cohort) < 16:
            partial.append({"ordinal": ordinal, "layer": layer, "rank_count": len(cohort)})
            continue
        if len(layers[layer]) != 400 or any(row["batch_tokens"] != [8192] * 4 or
                                           row["source_rows"] != 2048 or row["active_rows"] != 2048
                                           for row in cohort.values()):
            raise ValueError("Unexpected source geometry in the selected batch")
        sends = Counter()
        for rank in range(16):
            row = cohort[rank]
            sends.update(dict(row["sent_by_expert"]))
        if sum(sends.values()) != 196608:
            raise ValueError("Recorded expert sends disagree with full Top-6 geometry")
        for rank in range(16):
            if cohort[rank]["received"] != [sends[i] for i in range(rank * 25, (rank + 1) * 25)]:
                raise ValueError(f"Independent receive count disagrees for ordinal {ordinal}, layer {layer}, rank {rank}")
        allowed = defaultdict(set)
        counts = defaultdict(Counter)
        for slot, expert in enumerate(layers[layer]):
            owner = slot // 25
            expert_dp = expert, owner // 4
            allowed[expert_dp].add(owner)
            counts[expert_dp][owner] += sends[slot]
        receive = [sum(cohort[r]["received"]) for r in range(16)]
        low, high = 12288, max(receive)
        while low < high:
            mid = (low + high) // 2
            if rebalance(counts, allowed, mid) is not None:
                high = mid
            else:
                low = mid + 1
        samples.append({"ordinal": ordinal, "layer": layer, "actual_receive_max": max(receive),
                        "best_same_dp_bound": low, "worst_rank_dispatch_ms": max(row["dispatch_stream_ms"]
                                                                                 for row in cohort.values())})
    if not samples:
        raise ValueError("No complete observed four-DP sample")
    summary = {layer: {"count": len(rows),
                       "median_possible_receive_reduction": median(r["actual_receive_max"] - r["best_same_dp_bound"] for r in rows)}
               for layer in (0, 9, 19) if (rows := [row for row in samples if row["layer"] == layer])}
    return {"scope": "Measured cold-64K sender and receiver counts. Same-DP bounds are a capacity calculation "
                     "for existing replicas, before any dispatch-speed or policy-cost validation.",
            "placement_sha256": sha256(raw_placement).hexdigest(), "source_rank_sha256": hashes,
            "layer_summary": summary, "complete": samples, "partial": partial}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(audit(parser.parse_args().job), indent=2, allow_nan=False))
