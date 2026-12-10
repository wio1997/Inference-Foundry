"""Locate the first native DSpark decision that differs on the observed long tail."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


FIELDS = ("prefix_len", "verify_len", "acc_len", "correct_drafts", "cap_trim", "bonus_token", "draft_tokens")


def arm(pair, name):
    directory = Path((pair / f"{name}.path").read_text().strip())
    assert (directory / "formal.exit").read_text().strip() == "0"
    raw = (directory / "runtime/greedy-replay/samples.jsonl").read_bytes()
    metadata = json.loads((directory / "greedy-replay.json").read_bytes())
    digest = sha256(raw).hexdigest()
    assert metadata["samples_sha256"] == digest and metadata["output_tokens"] == 1024
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 2 and [r["occurrence"] for r in rows] == [1, 2]
    assert all(r["dp"] == 0 and r["input_sha256"] == metadata["input_sha256"] for r in rows)
    return rows, digest


def compare(left, right):
    assert left["input_sha256"] == right["input_sha256"]
    tokens = [r["generated_token_ids"] for r in (left, right)]
    assert all(len(seq) == 1024 for seq in tokens)
    prefix = next((i for i, (a, b) in enumerate(zip(*tokens)) if a != b), 1024)
    native = [r["native_verify"] for r in (left, right)]
    changes = None
    for pos, (a, b) in enumerate(zip(*native), start=1):
        fields = [key for key in FIELDS if a[key] != b[key]]
        if fields:
            changes = {"ordinal": pos, "fields": fields, "prefix_lens": [a["prefix_len"], b["prefix_len"]],
                       "accept_lengths": [a["acc_len"], b["acc_len"]],
                       "correct_drafts": [a["correct_drafts"], b["correct_drafts"]],
                       "both_same_graph_key": a.get("verify_tokens_graph_key") == b.get("verify_tokens_graph_key")}
            break
    return {
        "common_output_prefix_tokens": prefix, "first_native_record_difference": changes,
        "native_records_by_arm": [len(rows) for rows in native],
        "request_metadata": [
            {k: row[k] for k in ("verify_rounds", "proposed_drafts", "accepted_drafts",
                                 "native_verify_count_matches_terminal", "elapsed_s")}
            for row in (left, right)
        ],
    }


def summarize(pair):
    assert (pair / "pair.exit").read_text().strip() == "0"
    (a, ad), (b, bd) = (arm(pair, name) for name in ("global", "scoped"))
    return {
        "input_sha256": a[0]["input_sha256"], "raw_sha256": {"global": ad, "scoped": bd},
        "repeat": {"global": compare(*a), "scoped": compare(*b)},
        "matched_global_vs_scoped": [compare(x, y) for x, y in zip(a, b, strict=True)],
        "scope": "Cold exact formal tail input, DP0, native per-request Verify records and observed output tokens.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", type=Path)
    print(json.dumps(summarize(p.parse_args().pair), indent=2, allow_nan=False))
