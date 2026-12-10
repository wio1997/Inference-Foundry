"""Reduce the short numeric probe to token-prefix and logprob comparisons."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


def summarize(samples, receipt, *, target_only=False):
    raw = samples.read_bytes()
    grouped = defaultdict(dict)
    for line in raw.splitlines():
        row = json.loads(line)
        ident = (row["dp"], row["maximum_output_tokens"], row["repeat"])
        inputs = grouped[row["input_sha256"]]
        assert ident not in inputs
        inputs[ident] = row
    accepted = json.loads(receipt.read_bytes())
    assert len(grouped) == 2 and accepted["samples"] == 16
    assert accepted.get("target_only", False) == target_only
    result = {}
    for input_sha, rows in sorted(grouped.items()):
        assert len(rows) == 8
        all_first_tokens = set()
        cases = []
        for dp in (0, 2):
            short = [rows[dp, 1, attempt] for attempt in (1, 2)]
            long = [rows[dp, 32, attempt] for attempt in (1, 2)]
            all_first_tokens.update(row["token_ids"][0] for row in short + long)
            assert all(row["verify_rounds"] == 0 for row in short)
            assert all((row["verify_rounds"] == 0 if target_only else row["verify_rounds"] > 0) for row in long)
            prefix = next((i for i, values in enumerate(zip(*(row["token_ids"] for row in long)))
                           if values[0] != values[1]), 32)
            assert len(short[0]["token_ids"]) == len(short[1]["token_ids"]) == 1
            assert len(long[0]["token_ids"]) == len(long[1]["token_ids"]) == 32
            chosen = [next((v["logprob"] for v in row["first_token_top_logprobs"]
                            if v["id"] == row["token_ids"][0]), None) for row in short]
            logprob_difference = None
            if all(value is not None for value in chosen) and short[0]["token_ids"] == short[1]["token_ids"]:
                logprob_difference = abs(chosen[1] - chosen[0])
            cases.append({
                "dp": dp,
                "same_first_token_on_repeated_one_token_requests": short[0]["token_ids"] == short[1]["token_ids"],
                "one_token_selected_logprob_absolute_difference": logprob_difference,
                "repeated_32_token_common_prefix_length": prefix,
                "verify_rounds": [row["verify_rounds"] for row in long],
                "accepted_drafts": [row["accepted_drafts"] for row in long],
                "proposed_drafts": [row["proposed_drafts"] for row in long],
            })
        result[input_sha] = {"first_token_agrees_across_dp_groups_and_limits": len(all_first_tokens) == 1,
                             "same_dp_checks": cases}
    return {
        "scope": "C1 probes with cold cache and the actual selected DP rank checked by the runner. "
                 "First divergence is a token boundary. A first-token logprob change can precede it.",
        "samples_sha256": sha256(raw).hexdigest(),
        "receipt_sha256": sha256(receipt.read_bytes()).hexdigest(),
        "target_only": target_only,
        "inputs": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--target-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.samples, args.receipt, target_only=args.target_only), indent=2))
