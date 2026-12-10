"""Summarize rank coverage and exact-index checks from the model log."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


MARKER = '{"event": "deepinfer-grouped-prefill-qli-shadow"'
BUCKETS = ((0, 8192), (8192, 32768), (32768, 65536), (65536, 114688), (114688, None))


def summarize(stream, expected_ranks):
    decoder = json.JSONDecoder()
    by_sample = {}
    for line in stream:
        start = line.find(MARKER)
        if start >= 0:
            record, _ = decoder.raw_decode(line[start:])
            rank, bucket = record["rank"], record["bucket"]
            if not 0 <= rank < expected_ranks or not 0 <= bucket < len(BUCKETS):
                raise ValueError(f"Unexpected rank {rank} or bucket {bucket}")
            low, high = BUCKETS[bucket]
            longest = record["max_compressed_prefix"]
            if not (longest >= low and (high is None or longest < high)):
                raise ValueError(f"Rank {rank} has prefix {longest} outside bucket {bucket}")
            key = (bucket, rank)
            if key in by_sample and by_sample[key] != record:
                raise ValueError(f"Conflicting sample for rank {rank} and bucket {bucket}")
            by_sample[key] = record

    by_bucket = defaultdict(list)
    for (bucket, _), sample in sorted(by_sample.items()):
        by_bucket[bucket].append(sample)
    rows = []
    for bucket, samples in by_bucket.items():
        observed = {sample["rank"] for sample in samples}
        rows.append({
            "bucket": bucket,
            "compressed_prefix_range": list(BUCKETS[bucket]),
            "ranks": sorted(observed),
            "missing_ranks": sorted(set(range(expected_ranks)) - observed),
            "max_query_group_width": max(sample["max_query_group_width"] for sample in samples),
            "max_compressed_prefix": max(sample["max_compressed_prefix"] for sample in samples),
            "all_raw_indices_equal": all(sample["raw_indices_equal"] for sample in samples),
        })
    return {"expected_ranks": expected_ranks, "sample_count": len(by_sample), "by_bucket": rows,
            "any_mismatch": any(not sample["raw_indices_equal"] for sample in by_sample.values()),
            "samples": list(by_sample.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server_log", type=Path)
    parser.add_argument("--ranks", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.server_log.open(encoding="utf-8", errors="replace") as source:
        result = summarize(source, args.ranks)
    output = json.dumps(result, indent=2) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        args.output.write_text(output)
