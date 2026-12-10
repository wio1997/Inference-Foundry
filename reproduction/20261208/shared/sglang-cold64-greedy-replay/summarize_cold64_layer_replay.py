"""Locate the first sampled tensor differences among three identical cold inputs."""

import argparse
import base64
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


def read(directory):
    records = defaultdict(dict)
    pins = {}
    for path in sorted(directory.glob("layer-probe-rank-*.jsonl")):
        raw = path.read_bytes()
        pins[path.name] = sha256(raw).hexdigest()
        for line in raw.splitlines():
            obj = json.loads(line)
            tag = obj["arm"]
            assert tag["target_dp"] == 0
            assert path.name == f"layer-probe-rank-{obj['rank']:02}.jsonl"
            key = obj["rank"], tag["occurrence"]
            subkey = obj["prefix"], obj["rows"]
            assert subkey not in records[key] and obj["samples"]
            records[key][subkey] = obj["samples"]
    if not records:
        raise ValueError("No armed target layer snapshots")
    return records, pins


def compare(a, b):
    common = sorted(a.keys() & b.keys())
    shape_differences = []
    compared = 0
    count = 0
    first = None
    for prefix, rows in common:
        left, right = (arm[(prefix, rows)] for arm in (a, b))
        labels = lambda entries: [(v["event"], v["layer"], v["field"], v["shape"], v["dtype"]) for v in entries]
        if labels(left) != labels(right):
            shape_differences.append({"prefix": prefix, "rows": rows})
            continue
        for x, y in zip(left, right):
            compared += 1
            if x["bits"] != y["bits"]:
                count += 1
                if first is None:
                    p, q = (base64.b64decode(item["bits"], validate=True) for item in (x, y))
                    assert len(p) == len(q)
                    first = {"prefix": prefix, "rows": rows, "event": x["event"], "layer": x["layer"],
                             "field": x["field"], "dtype": x["dtype"], "sample_bytes": len(p),
                             "different_bytes": sum(u != v for u, v in zip(p, q))}
    return {"matched_chunks": len(common), "unmatched_chunks": sorted(a.keys() ^ b.keys()),
            "different_snapshot_shapes": shape_differences, "tensor_comparisons": compared,
            "different_tensors": count, "first_sampled_difference": first}


def summarize(directory):
    records, pins = read(directory)
    verified = [json.loads(line) for line in (directory / "samples.jsonl").read_bytes().splitlines()]
    assert len(verified) == 3 and all(row["dp"] == 0 and row["verify_rounds"] == 0 for row in verified)
    assert len({row["input_sha256"] for row in verified}) == 1
    by_rank = {}
    rank_ids = {key[0] for key in records}
    for rank in sorted(rank_ids):
        by_rank[str(rank)] = []
        for first, second in combinations(range(1, 4), 2):
            left, right = records.get((rank, first)), records.get((rank, second))
            if not left or not right:
                continue
            by_rank[str(rank)].append({"occurrences": [first, second], **compare(left, right)})
    if not any(by_rank.values()):
        raise ValueError("No repeated tensor samples found")
    return {"rank_receipts_sha256": pins, "target_only_requests": verified, "comparisons": by_rank,
            "scope": "Only the first 256 elements of each captured last row. A first sampled difference does not exclude an earlier unsampled tensor or KV difference."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2, allow_nan=False))
