#!/usr/bin/env python3
"""Compare paired Prefill and Decode greedy receipts without exporting token sequences."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def read_receipts(path):
    source = path.read_bytes()
    rows = {}
    for line in source.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["case"], row["rank"], row["repetition"])
        if key in rows:
            raise ValueError(f"{path.name} repeats case/rank/repetition {key}")
        if not row["valid"] or row["actual_rank"] != row["rank"]:
            raise ValueError(f"{path.name} has an invalid greedy receipt at {key}")
        if len(row["prefill_ids"]) != 1 or not row["prefill_output_top_logprobs"][0]:
            raise ValueError(f"{path.name} lacks the Prefill output at {key}")
        expected_first = row["prefill_ids"][0]
        if row["output_ids"][0] != expected_first:
            raise ValueError(f"{path.name} changed the first token between Prefill and Decode at {key}")
        top_scores = row["prefill_output_top_logprobs"][0]
        if not any(token == expected_first and logprob == top_scores[0][0]
                   for logprob, token, _ in top_scores):
            raise ValueError(f"{path.name} did not select the highest Prefill logprob at {key}")
        rows[key] = row
    if not rows:
        raise ValueError(f"{path.name} contains no receipts")
    return rows, sha256(source).hexdigest()


def compare(left, right):
    if left["prompt_tokens"] != right["prompt_tokens"]:
        raise ValueError("Compared requests have different prompt lengths")
    actual_hashes = (left.get("prompt_sha256"), right.get("prompt_sha256"))
    if all(actual_hashes) and actual_hashes[0] != actual_hashes[1]:
        raise ValueError("Compared requests have different prompt hashes")
    a, b = left["output_ids"], right["output_ids"]
    if len(a) != len(b):
        raise ValueError("Compared requests have different output lengths")
    first_divergence = next((p for p, pair in enumerate(zip(a, b), 1) if pair[0] != pair[1]), None)
    a_top = left["prefill_output_top_logprobs"][0]
    b_top = right["prefill_output_top_logprobs"][0]
    same_first = left["prefill_ids"] == right["prefill_ids"]
    a_logprobs = {token: logprob for logprob, token, _ in a_top}
    b_logprobs = {token: logprob for logprob, token, _ in b_top}
    return {
        "prompt_hash_verified": all(actual_hashes),
        "input_tokens": left["prompt_tokens"],
        "output_tokens": len(a),
        "first_divergence_token_1based": first_divergence,
        "same_finish_reason": left["finish_reason"] == right["finish_reason"],
        "same_prefill_first_token": same_first,
        "same_prefill_top_logprobs": a_logprobs == b_logprobs,
        "prefill_first_token_logprob_difference": abs(a_top[0][0] - b_top[0][0]) if same_first else None,
    }


def summarize(first, second):
    a, a_sha = read_receipts(first)
    b, b_sha = read_receipts(second)
    if a.keys() != b.keys():
        raise ValueError("The two Prefill routes did not return the same cases, ranks and repetitions")
    if any(repetition not in (1, 2) for _, _, repetition in a):
        raise ValueError("Expected exactly two repetitions per case and Decode rank")
    cross_route = []
    repeat = {"P1": [], "P2": []}
    for case, rank, repetition in sorted(a):
        key = (case, rank, repetition)
        cross_route.append({"case": case, "rank": rank, "repetition": repetition, **compare(a[key], b[key])})
        if repetition == 1:
            other_key = (case, rank, 2)
            if other_key not in a:
                raise ValueError(f"No second repetition for {case}, rank {rank}")
            for role, rows in (("P1", a), ("P2", b)):
                repeat[role].append({"case": case, "rank": rank, **compare(rows[key], rows[other_key])})
        elif (case, rank, 1) not in a:
            raise ValueError(f"No first repetition for {case}, rank {rank}")
    return {
        "input_receipt_sha256": {"P1": a_sha, "P2": b_sha},
        "cross_route": cross_route,
        "within_route_repetitions": repeat,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first_prefill", type=Path)
    parser.add_argument("second_prefill", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.first_prefill, args.second_prefill), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
