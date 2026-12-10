"""Report DSpark repetitions and locate a token disagreement in observed Verify frames."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def records(path):
    raw = path.read_bytes()
    data = [json.loads(line) for line in raw.splitlines()]
    assert len(data) == 4
    assert {(row["dp"], row["occurrence"]) for row in data} == {(dp, r) for dp in (0, 2) for r in (1, 2)}
    return {(row["dp"], row["occurrence"]): row for row in data}, sha256(raw).hexdigest()


def enclosing_verify(row, token_index):
    previous = None
    for frame in row["verify_progress_frames"]:
        if frame["committed"] >= token_index + 1:
            return {"previous_observed": previous, "at_or_after": frame}
        previous = frame
    return None


def compare(a, b):
    assert a["input_sha256"] == b["input_sha256"]
    left, right = (x["generated_token_ids"] for x in (a, b))
    assert len(left) == len(right) == 128
    prefix = next((i for i, (p, q) in enumerate(zip(left, right)) if p != q), len(left))
    return {
        "common_prefix_tokens": prefix,
        "first_token_equal": left[0] == right[0],
        "first_token_score_equal": a["standalone_first_token"] == b["standalone_first_token"],
        "verification_at_first_difference": (
            [enclosing_verify(row, prefix) for row in (a, b)] if prefix < len(left) else None
        ),
        "request_metadata": [
            {name: row[name] for name in ("verify_rounds", "proposed_drafts", "accepted_drafts",
                                          "acceptance_histogram", "elapsed_s")} for row in (a, b)
        ],
    }


def summarize(pair):
    assert (pair / "pair.exit").read_text().strip() == "0"
    arms, digests = {}, {}
    for mode in ("global", "scoped"):
        stage = Path((pair / f"{mode}.path").read_text().strip())
        assert (stage / "formal.exit").read_text().strip() == "0"
        arm, sha = records(stage / "runtime/greedy-replay/samples.jsonl")
        job = json.loads((stage / "greedy-replay.json").read_bytes())
        assert job["samples_sha256"] == sha and job["output_tokens"] == 128 and job["requests"] == 4
        arms[mode], digests[mode] = arm, sha
    return {
        "data_sha256": digests,
        "same_dp_repetitions": {
            name: {str(dp): compare(arm[dp, 1], arm[dp, 2]) for dp in (0, 2)}
            for name, arm in arms.items()
        },
        "global_vs_scoped": {
            f"dp_{dp}_repeat_{repeat}": compare(arms["global"][dp, repeat], arms["scoped"][dp, repeat])
            for dp, repeat in arms["global"]
        },
        "scope": "Matched cold greedy streams, DP pinned, same 128 output tokens. Stream frames can cover several Verify rounds.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", type=Path)
    print(json.dumps(summarize(p.parse_args().pair), indent=2, allow_nan=False))
