#!/usr/bin/env python3
"""Build deterministic token-ID prompts for 2P1D workload validation."""

import argparse
import hashlib
import json
from pathlib import Path
import random


TOKENIZER_SHA256 = "23136b659802e7e16fc849c551ac4a05a85e708732adeed010610b11dce85290"
CONTRACT = Path(__file__).with_name("benchmark-contract.json")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--requests-per-length", type=int, required=True)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--out", type=Path, required=True, help="New JSONL dataset path")
    args = parser.parse_args()
    if args.requests_per_length < 1:
        parser.error("requests per length must be positive")
    return args


def token_pool(raw_tokenizer):
    tokenizer = json.loads(raw_tokenizer)
    special_ids = {entry["id"] for entry in tokenizer["added_tokens"] if entry["special"]}
    return sorted(token for token in tokenizer["model"]["vocab"].values()
                  if 1000 <= token < 10000 and token not in special_ids)


def requests(contract, pool, seed, count):
    groups = ("formal_input_tokens", "screening_input_tokens")
    for group in groups:
        for length in contract[group]:
            for index in range(count):
                request_id = f"{group}-{length}-{index:04d}"
                # Independent random state keeps earlier IDs unaffected by changing the cohort size.
                rng = random.Random(f"{seed}:{request_id}")
                ids = rng.choices(pool, k=length)
                yield {
                    "id": request_id,
                    "prompt": ids,
                    "input_tokens": length,
                    "max_tokens": contract["required_output_tokens"],
                    "prompt_sha256": hashlib.sha256(
                        json.dumps(ids, separators=(",", ":")).encode()
                    ).hexdigest(),
                }


def main():
    args = cli()
    contract = json.loads(CONTRACT.read_text())
    raw = args.tokenizer_json.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("The tokenizer does not match the frozen model snapshot")
    pool = token_pool(raw)
    if not pool:
        raise ValueError("No usable ordinary token IDs in the specified ID range")
    with args.out.open("x", encoding="utf-8") as output:
        for row in requests(contract, pool, args.seed, args.requests_per_length):
            output.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
