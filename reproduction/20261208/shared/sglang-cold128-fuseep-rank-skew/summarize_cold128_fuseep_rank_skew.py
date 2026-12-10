"""Reconcile real expert dispatch traffic and arrival timing across EP16 ranks."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import groupby
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median


EP = 16
SLOTS = 25
TOP_K = 6
EXPERTS = EP * SLOTS


def score_ranks(values):
    ranks = [0.0] * len(values)
    start = 0
    for _, tied in groupby(sorted(enumerate(values), key=lambda row: row[1]), key=lambda row: row[1]):
        indices = [i for i, _ in tied]
        for index in indices:
            ranks[index] = start + (len(indices) + 1) / 2
        start += len(indices)
    return ranks


def spearman(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx, ry = score_ranks(x), score_ranks(y)
    mx, my = mean(rx), mean(ry)
    xx = sum((value - mx) ** 2 for value in rx)
    yy = sum((value - my) ** 2 for value in ry)
    xy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return xy / sqrt(xx * yy)


def validate(rows, key):
    traffic = []
    global_hist = [0] * EXPERTS
    for rank, row in enumerate(rows):
        local = [0] * EP
        assert 0 <= row["active_rows"] <= row["source_rows"] == row["submitted_rows"]
        assert 0 <= row["launch_ns"] <= row["submit_return_ns"]
        assert isfinite(row["dispatch_stream_ms"]) and row["dispatch_stream_ms"] > 0
        assert len(row["received"]) == SLOTS and all(n >= 0 for n in row["received"])
        seen = set()
        for expert, count in row["sent_by_expert"]:
            assert 0 <= expert < EXPERTS and expert not in seen and count > 0
            seen.add(expert)
            global_hist[expert] += count
            local[expert // SLOTS] += count
        assert sum(local) == row["active_rows"] * TOP_K, (key, rank, "active routes")
        traffic.append(local)
    received = [sum(row["received"]) for row in rows]
    for rank, row in enumerate(rows):
        start = rank * SLOTS
        assert global_hist[start:start + SLOTS] == row["received"], (key, rank, "device receive counts")
        assert sum(sender[rank] for sender in traffic) == received[rank]
        assert received[rank] <= row["capacity"], (key, rank, "allocated capacity")
    return traffic, global_hist, received


def summarize_case(rows, key):
    traffic, histogram, received = validate(rows, key)
    launch = [r["launch_ns"] for r in rows]
    local_rows = [r["source_rows"] for r in rows]
    streams = [r["dispatch_stream_ms"] for r in rows]
    active = [r["active_rows"] for r in rows]
    remote = [count - traffic[rank][rank] for rank, count in enumerate(received)]
    first = min(launch)
    launch_ms = [(t - first) / 1e6 for t in launch]
    mean_received = sum(received) / EP
    return {"ordinal": key[0], "layer": key[1], "batch_tokens": key[2],
            "local_rows": local_rows, "active_rows": active, "capacity_per_rank": [r["capacity"] for r in rows],
            "send_to_owner": traffic, "per_expert_receives": histogram, "rank_receives": received,
            "rank_remote_receives": remote, "rank_launch_offset_ms": launch_ms, "rank_dispatch_stream_ms": streams,
            "rank_submit_cpu_ms": [(r["submit_return_ns"] - r["launch_ns"]) / 1e6 for r in rows],
            "max_to_mean_received": max(received) / mean_received if mean_received else None,
            "max_rank_receive": max(received), "peak_expert_receive": max(histogram),
            "host_launch_spread_ms": max(launch_ms), "max_rank_stream_ms": max(streams),
            "receive_vs_stream_spearman": spearman(received, streams),
            "remote_receive_vs_stream_spearman": spearman(remote, streams),
            "launch_offset_vs_stream_spearman": spearman(launch_ms, streams)}


def metrics(cases):
    fields = ("max_to_mean_received", "max_rank_receive", "peak_expert_receive", "host_launch_spread_ms",
              "max_rank_stream_ms", "receive_vs_stream_spearman", "remote_receive_vs_stream_spearman",
              "launch_offset_vs_stream_spearman")
    result = {"cases": len(cases)}
    for key in fields:
        values = sorted(case[key] for case in cases if case[key] is not None)
        if values:
            result[key] = {"minimum": values[0], "median": median(values), "maximum": values[-1]}
    return result


def summarize(directory):
    matches = defaultdict(dict)
    sources = {}
    for path in sorted(directory.glob("rank-??.jsonl")):
        rank = int(path.stem.split("-")[-1])
        assert 0 <= rank < EP
        raw = path.read_bytes()
        sources[path.name] = sha256(raw).hexdigest()
        for line in raw.splitlines():
            row = json.loads(line)
            key = row["ordinal"], row["layer"], tuple(row["batch_tokens"])
            assert row["rank"] == rank and rank not in matches[key]
            matches[key][rank] = row
    samples = []
    incomplete = []
    for key, ranks in sorted(matches.items()):
        if set(ranks) != set(range(EP)):
            incomplete.append({"ordinal": key[0], "layer": key[1], "batch_tokens": key[2],
                               "missing_ranks": sorted(set(range(EP)) - ranks.keys())})
            continue
        samples.append(summarize_case([ranks[rank] for rank in range(EP)], key))
    if not samples:
        raise ValueError("No complete EP16 dispatch sample")
    cohorts = defaultdict(list)
    for sample in samples:
        cohorts[(max(sample["local_rows"]), sum(n > 128 for n in sample["batch_tokens"]))].append(sample)
    return {"scope": "Instrumented cold 128K wave, one host. Rank stream events and host launch timestamps have different boundaries. Association is not causal evidence.",
            "rank_receipt_sha256": sources, "matched_cases": len(samples), "incomplete_cases": incomplete,
            "cohorts": [{"max_sender_rows": shape, "large_prefill_dp_groups": dp, **metrics(cohort)}
                        for (shape, dp), cohort in sorted(cohorts.items())], "samples": samples}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory.resolve(strict=True)), indent=2, allow_nan=False))
