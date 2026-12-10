"""Compare the same frozen target-only request under the two AllReduce scopes."""

import argparse
from collections import Counter
import json
from pathlib import Path

from summarize_cold64_layer_replay import compare, read


def evidence(global_stage, scoped_stage, global_summary, scoped_summary):
    references = [json.loads(p.read_bytes()) for p in (global_summary, scoped_summary)]
    records = [read(stage) for stage in (global_stage, scoped_stage)]
    for summary, (_, hashes, _) in zip(references, records):
        assert summary["rank_receipts_sha256"] == hashes
        assert summary["tp_reduced_output_agreement"] == {"groups": 48, "different_across_ranks": 0}
    requests = [row["target_only_requests"] for row in references]
    assert all(len(samples) == 3 for samples in requests)
    assert len({r["input_sha256"] for samples in requests for r in samples}) == 1
    assert all(r["dp"] == 0 and r["verify_rounds"] == 0 for samples in requests for r in samples)
    out = {}
    for name, summary, samples in zip(("global", "scoped"), references, requests):
        chunks = [c for pairs in summary["comparisons"].values() for pair in pairs for c in pair["chunks"]]
        assert len(chunks) == 96 and all(c["matched_chunks"] == 1 and not c["different_snapshot_shapes"]
                                        for c in chunks)
        out[name] = {
            "repeat_pairs": len(chunks),
            "repeat_pairs_with_differences": sum(bool(c["different_tensors"]) for c in chunks),
            "first_token": [r["first_token_top_logprobs"][0] for r in samples],
        }
    left, right = (record[0] for record in records)
    assert left.keys() == right.keys()
    cross = Counter()
    boundaries = Counter()
    for key, a in left.items():
        b = right[key]
        assert a.keys() == b.keys()
        for window in sorted(a):
            item = compare({window: a[window]}, {window: b[window]})
            assert item["matched_chunks"] == 1 and not item["different_snapshot_shapes"]
            earliest = item["first_sampled_difference"]
            name = f"{earliest['layer']}:{earliest['event']}" if earliest else "identical"
            cross[name] += 1
            for name, counts in item["attention_boundaries"].items():
                boundaries[name] += counts["different"]
    assert sum(cross.values()) == 96
    return {
        **out, "matched_rank_request_chunks": sum(cross.values()),
        "cross_mode_earliest_sampled_differences": dict(cross),
        "cross_mode_attention_boundaries_with_differences": dict(boundaries),
        "scope": "Source-pinned target-only repeated requests, exact chunk and rank alignment, including full-row attention digests.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("global_stage", "scoped_stage", "global_summary", "scoped_summary"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(evidence(a.global_stage, a.scoped_stage, a.global_summary, a.scoped_summary),
                     indent=2, allow_nan=False))
