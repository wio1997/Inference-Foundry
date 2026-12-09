"""Compare the historical cold32K tail's generation text across three qualified runs."""

import argparse
from hashlib import sha256
import json
from os.path import commonprefix
from pathlib import Path
from runpy import run_path

ORIGINAL = "642fc3c9fddc9da883a84eaa747707009101105736c13f033742d57b20a7b836"
QUALITY = "3ea9e948ee0ef2e9e90e20c3e7c17b93d4bf0e842922b7285b0e102d2a6b6087"


def measured(run, expected, read_streams, load_times):
    root = run / "aisbench"
    raw = (root / "formal_32768_validated.json").read_bytes()
    if sha256(raw).hexdigest() != expected or sha256((run / "fixed-answer-32768.json").read_bytes()).hexdigest() != QUALITY:
        raise ValueError("A formal or fixed-answer receipt changed")
    r = json.loads(raw)
    q = r["request"]
    if (q["input_tokens"], q["successful"], q["output_tokens"], q["max_concurrency"]) != (32768, 32, 1024, 16) or not (
        r["steady_activity_passed"] and q["exact_actual_inputs_match_shared_dataset"]
    ):
        raise ValueError("The three runs did not use qualified cold32K settings")
    replies = {}
    streams = read_streams(root, q, load_times, replies)
    if not all(isinstance(text, str) and text for text in replies.values()):
        raise ValueError("A retained full prediction is missing")
    return {"streams": streams, "replies": replies, "formal_sha256": expected,
            "output_tps": q["output_tokens_per_s"], "duration_seconds": q["duration_s"]}


def audit(original, selected, alternative, paired, stream_tools, timeline):
    record = json.loads(paired.read_bytes())
    if record["requests_with_counters_in_both_runs"] != 32 or any(
        record[k]["association_method"] != "exact_input_token_prefix" for k in ("selected", "alternative")
    ):
        raise ValueError("Expected exact token-prefix assignments to all 32 requests")
    tail = record["historical_terminal_input"]["input_sha256"]
    reader = run_path(str(stream_tools))["read_streams"]
    clock = run_path(str(timeline))["load_times"]
    arms = {
        "original": measured(original, ORIGINAL, reader, clock),
        "selected_diagnostic": measured(selected, record["selected"]["formal_sha256"], reader, clock),
        "vote_off_diagnostic": measured(alternative, record["alternative"]["formal_sha256"], reader, clock),
    }
    keys = arms["original"]["streams"].keys()
    if tail not in keys or any(run["streams"].keys() != keys for run in arms.values()):
        raise ValueError("The three observed windows have different frozen inputs")
    pairs = (("original", "selected_diagnostic"), ("original", "vote_off_diagnostic"),
             ("selected_diagnostic", "vote_off_diagnostic"))
    return {
        "scope": "Free-generation text identity and client timing. Prefix lengths count characters, not tokens. Fixed answers passed separately.",
        "matched_frozen_inputs": len(keys),
        "arms": {name: {k: v for k, v in run.items() if k not in ("streams", "replies")} for name, run in arms.items()},
        "pairwise_identical_output_counts": {f"{a}__{b}": sum(
            arms[a]["replies"][k] == arms[b]["replies"][k] for k in keys) for a,b in pairs},
        "historical_terminal_input_sha256": tail,
        "terminal_pairwise_common_prefix_characters": {f"{a}__{b}": len(commonprefix((
            arms[a]["replies"][tail], arms[b]["replies"][tail]))) for a,b in pairs},
        "terminal_output_lengths_characters": {name: len(run["replies"][tail]) for name, run in arms.items()},
        "terminal_post_first_seconds": {name: run["streams"][tail][-1] - run["streams"][tail][1]
                                        for name,run in arms.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "selected", "alternative", "paired", "stream_tools", "timeline"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(audit(**vars(a)), indent=2))
