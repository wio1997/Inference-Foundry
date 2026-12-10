"""Compare matched HC rows from the deterministic AllReduce and ReduceScatter runs."""

import argparse
import base64
import json
from pathlib import Path

from summarize_cold64_layer_replay import magnitude, read


def compare(control, candidate, control_summary, candidate_summary):
    baseline, adapted = (json.loads(p.read_bytes()) for p in (control_summary, candidate_summary))
    before, after = (r["target_only_requests"] for r in (baseline, adapted))
    assert len(before) == len(after) == 3
    assert len({item["input_sha256"] for item in before + after}) == 1
    assert adapted["verified_row_reduce_scatter_events"] == 192
    assert baseline["tp_reduced_output_agreement"] == {"groups": 48, "different_across_ranks": 0}

    left, left_hashes, _ = read(control)
    right, right_hashes, _ = read(candidate)
    assert left_hashes == baseline["rank_receipts_sha256"]
    assert right_hashes == adapted["rank_receipts_sha256"]
    assert left.keys() == right.keys()
    layers = {}
    for layer in (20, 21):
        groups = partial_changes = output_changes = 0
        max_error = 0.0
        for rank_request, windows in left.items():
            assert windows.keys() == right[rank_request].keys()
            for chunk, control_fields in windows.items():
                fields = [{x["event"]: x for x in samples if x["layer"] == layer}
                          for samples in (control_fields, right[rank_request][chunk])]
                p, q = (obj["attn_wo_b_output"] for obj in fields)
                partial_changes += p["full_rows_sha256"] != q["full_rows_sha256"]
                x, y = (obj["attention_output"] for obj in fields)
                assert x["shape"] == y["shape"] and x["dtype"] == y["dtype"]
                output_changes += x["bits"] != y["bits"]
                error = magnitude(base64.b64decode(x["bits"], validate=True),
                                  base64.b64decode(y["bits"], validate=True), x["dtype"])
                max_error = max(max_error, error["max_absolute_error"])
                groups += 1
        assert groups == 96
        layers[str(layer)] = {"matched_rank_request_chunks": groups, "wo_b_partial_differences": partial_changes,
                              "hc_output_sample_differences": output_changes, "max_abs_sample_difference": max_error}

    comparisons = [chunk for pairs in adapted["comparisons"].values() for pair in pairs for chunk in pair["chunks"]]
    assert len(comparisons) == 96
    assert all(c["matched_chunks"] == 1 and not c["different_snapshot_shapes"] for c in comparisons)
    return {"layers": layers, "candidate_path_hits": adapted["verified_row_reduce_scatter_events"],
            "candidate_repeat_pairs": len(comparisons),
            "candidate_repeat_pairs_with_differences": sum(bool(c["different_tensors"]) for c in comparisons),
            "control_first_token": [r["first_token_top_logprobs"][0] for r in before],
            "candidate_first_token": [r["first_token_top_logprobs"][0] for r in after],
            "scope": "Same cold target-only request and row ownership. Local output error covers the first 256 values of each owned final row."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "control_summary", "candidate_summary"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.control, args.candidate, args.control_summary, args.candidate_summary),
                     indent=2, allow_nan=False))
