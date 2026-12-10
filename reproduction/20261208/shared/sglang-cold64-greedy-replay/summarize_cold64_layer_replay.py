"""Locate the first sampled tensor differences among three identical cold inputs."""

import argparse
import base64
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import struct


def read(directory):
    records = defaultdict(dict)
    pins = {}
    native_layers = set()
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
            native_layers.update(obj.get("native_moe_layers", ()))
    if not records:
        raise ValueError("No armed target layer snapshots")
    return records, pins, sorted(native_layers)


def compare(a, b):
    common = sorted(a.keys() & b.keys())
    shape_differences = []
    compared = 0
    count = 0
    first = None
    attention_counts = defaultdict(lambda: {"compared": 0, "different": 0})
    for prefix, rows in common:
        left, right = (arm[(prefix, rows)] for arm in (a, b))
        labels = lambda entries: [(v["event"], v["layer"], v["field"], v["shape"], v["dtype"],
                                   v.get("full_rows")) for v in entries]
        if labels(left) != labels(right):
            shape_differences.append({"prefix": prefix, "rows": rows})
            continue
        for x, y in zip(left, right):
            compared += 1
            full_rows = x.get("full_rows")
            different = (x["bits"] != y["bits"] or
                         x.get("full_rows_sha256") != y.get("full_rows_sha256"))
            if full_rows:
                key = f"{x['layer']}:{x['event']}"
                attention_counts[key]["compared"] += 1
                attention_counts[key]["different"] += different
            if different:
                count += 1
                if first is None:
                    p, q = (base64.b64decode(item["bits"], validate=True) for item in (x, y))
                    assert len(p) == len(q)
                    first = {"prefix": prefix, "rows": rows, "event": x["event"], "layer": x["layer"],
                             "field": x["field"], "dtype": x["dtype"], "sample_bytes": len(p),
                             "different_bytes": sum(u != v for u, v in zip(p, q))}
                    if full_rows:
                        first["full_rows"] = full_rows
                        first["different_full_rows_sha256"] = x["full_rows_sha256"] != y["full_rows_sha256"]
                    first.update(magnitude(p, q, x["dtype"]))
    return {"matched_chunks": len(common), "unmatched_chunks": sorted(a.keys() ^ b.keys()),
            "different_snapshot_shapes": shape_differences, "tensor_comparisons": compared,
            "different_tensors": count, "first_sampled_difference": first,
            "attention_boundaries": dict(attention_counts)}


def magnitude(a, b, dtype):
    formats = {"torch.float32": "f", "torch.float16": "e", "torch.int32": "i", "torch.int64": "q",
               "torch.int8": "b", "torch.uint8": "B"}

    def values(data):
        if dtype == "torch.bfloat16":
            return [struct.unpack("<f", b"\x00\x00" + data[i:i + 2])[0] for i in range(0, len(data), 2)]
        if dtype in formats:
            return [v for (v,) in struct.iter_unpack("<" + formats[dtype], data)]
        return []

    left, right = values(a), values(b)
    if not left:
        return {}
    finite = [(p, q) for p, q in zip(left, right) if isfinite(p) and isfinite(q)]
    return {"finite_sample_elements": len(finite),
            "different_finite_elements": sum(p != q for p, q in finite),
            "max_absolute_error": max((abs(p - q) for p, q in finite), default=None),
            "max_absolute_before": max((abs(p) for p, _ in finite), default=None)}


def summarize(directory, window_details=False, require_sublayers=False, require_attention=False,
              require_aligned_attention=False, require_row_reduce_scatter=False):
    records, pins, native_layers = read(directory)
    if require_sublayers:
        events = {t["event"] for windows in records.values() for samples in windows.values() for t in samples}
        expected = {"attention_input", "attention_output", "attention_post", "moe_input", "moe_output", "moe_post"}
        if expected - events:
            raise ValueError(f"Missing executed sublayer boundaries: {sorted(expected - events)}")
    reduced_hashes = defaultdict(set)
    row_scatter_events = 0
    if require_attention or require_aligned_attention or require_row_reduce_scatter:
        expected = {"attn_projection_input", "attn_query", "attn_backend_output",
                    "attn_wo_a_output", "attn_wo_b_output"}
        if require_aligned_attention:
            expected.update(("attn_cache_write_input", "attn_after_tp_reduce", "attn_before_hc_row_shard"))
        if require_row_reduce_scatter:
            expected.add("attn_cache_write_input")
        windows = {(prefix, 8192) for prefix in range(0, 65536, 8192)}
        if set(records) != {(rank, occurrence) for rank in range(4) for occurrence in range(1, 4)}:
            raise ValueError("Expected all four TP ranks for three occurrences")
        for key, recorded in records.items():
            if set(recorded) != windows:
                raise ValueError(f"Unexpected request chunk boundaries for {key}")
            for chunk, samples in recorded.items():
                for layer in (20, 21):
                    events = {t["event"]: t for t in samples if t["layer"] == layer and t.get("full_rows")}
                    if expected - events.keys():
                        raise ValueError(f"Missing attention boundaries for {key}, {chunk}, layer {layer}: "
                                         f"{sorted(expected - events.keys())}")
                    if require_aligned_attention:
                        if any(events[tag]["full_rows"] != 128 or events[tag]["shape"][0] != 128 for tag in expected):
                            raise ValueError(f"Attention boundaries do not cover the same full tail for {key}, {chunk}, layer {layer}")
                        after = events["attn_after_tp_reduce"]["full_rows_sha256"]
                        before_shard = events["attn_before_hc_row_shard"]["full_rows_sha256"]
                        if after != before_shard:
                            raise ValueError(f"Attention output changed before sharding for {key}, {chunk}, layer {layer}")
                        reduced_hashes[key[1], chunk, layer].add(after)
                    if require_row_reduce_scatter:
                        if any(events[tag]["full_rows"] != 128 or events[tag]["shape"][0] != 128 for tag in expected):
                            raise ValueError(f"Attention operands do not cover the full tail for {key}, {chunk}, layer {layer}")
                        local = events.get("attn_row_reduce_scatter")
                        if not local or local["full_rows"] != 32 or local["shape"] != [32, 5120]:
                            raise ValueError(f"Missing the local reduce-scatter result for {key}, {chunk}, layer {layer}")
                        if {"attn_after_tp_reduce", "attn_before_hc_row_shard"} & events.keys():
                            raise ValueError(f"Both attention reduction paths ran for {key}, {chunk}, layer {layer}")
                        row_scatter_events += 1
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
            entry = {"occurrences": [first, second], **compare(left, right)}
            if window_details:
                entry["chunks"] = [
                    {"prefix": key[0], "rows": key[1], **compare({key: left[key]}, {key: right[key]})}
                    for key in sorted(left.keys() & right.keys())
                ]
            by_rank[str(rank)].append(entry)
    if not any(by_rank.values()):
        raise ValueError("No repeated tensor samples found")
    return {"rank_receipts_sha256": pins, "target_only_requests": verified, "comparisons": by_rank,
            "native_moe_scope_layers": native_layers,
            "tp_reduced_output_agreement": {"groups": len(reduced_hashes),
                                            "different_across_ranks": sum(len(hashes) > 1 for hashes in reduced_hashes.values())},
            "verified_row_reduce_scatter_events": row_scatter_events,
            "scope": "First 256 elements of the captured last row, plus complete trailing-row digests at marked attention boundaries. This cannot exclude earlier differences in unobserved attention inputs or cache state."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--window-details", action="store_true")
    parser.add_argument("--require-sublayers", action="store_true")
    parser.add_argument("--require-attention", action="store_true")
    parser.add_argument("--require-aligned-attention", action="store_true")
    parser.add_argument("--require-row-reduce-scatter", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, args.window_details, args.require_sublayers, args.require_attention,
                               args.require_aligned_attention, args.require_row_reduce_scatter),
                     indent=2, allow_nan=False))
