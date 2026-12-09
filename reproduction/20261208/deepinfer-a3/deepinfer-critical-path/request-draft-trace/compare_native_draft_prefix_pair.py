"""Compare two exact-target native output prefix traces with their formal counters."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

TARGET = "4bb48240a9f5cd0e4f087b77e6e63b3a307564bde0285a045ad4eaa2e3dc5ffc"
FIXED = "3ea9e948ee0ef2e9e90e20c3e7c17b93d4bf0e842922b7285b0e102d2a6b6087"


def observed(run, counter_path):
    formal = (run / "aisbench/formal_32768_validated.json").read_bytes()
    control = json.loads(formal)
    req = control["request"]
    if (req["input_tokens"], req["successful"], req["output_tokens"], req["max_concurrency"]) != (32768, 32, 1024, 16) or not (
        req["exact_actual_inputs_match_shared_dataset"] and control["steady_activity_passed"]
    ):
        raise ValueError("Expected the frozen steady cold32K formal window")
    if sha256((run / "fixed-answer-32768.json").read_bytes()).hexdigest() != FIXED:
        raise ValueError("The fixed-answer receipt changed")
    counter_raw = counter_path.read_bytes()
    counters = json.loads(counter_raw)
    formal_sha = sha256(formal).hexdigest()
    if counters["formal_validation_sha256"] != formal_sha or len(counters["requests"]) != 32:
        raise ValueError("The draft counters bind a different formal run")
    entry, = (row for row in counters["requests"] if row["prompt_token_prefix_sha256"] == TARGET)

    selected = []
    for path in sorted((run / "draft-prefix-trace").glob("draft-prefix-*.json")):
        raw = path.read_bytes()
        data = json.loads(raw)
        if (data["prompt_token_prefix_sha256"], data["request_id_sha256"], data["rank"]) == (
            TARGET, entry["request_id_sha256"], entry["rank"]
        ):
            selected.append((data, sha256(raw).hexdigest()))
    prefix, raw_sha = selected[0] if len(selected) == 1 else (None, None)
    if not prefix or not prefix["complete_prefix"] or [pos["position"] for pos in prefix["positions"]] != list(range(1, 33)):
        raise ValueError("Expected one complete prefix for the formal native request identity")
    return {"formal_sha256": formal_sha, "draft_counters_sha256": sha256(counter_raw).hexdigest(),
            "prefix_trace_sha256": raw_sha, "formal_diagnostic_tps": req["output_tokens_per_s"],
            "native_request": entry, "positions": prefix["positions"]}


def comparison(selected_run, selected_counters, alternative_run, alternative_counters):
    a = observed(selected_run, selected_counters)
    b = observed(alternative_run, alternative_counters)
    different = next(((x, y) for x, y in zip(a["positions"], b["positions"])
                      if x["prefix_sha256"] != y["prefix_sha256"]), None)
    return {"scope": "Two qualifying diagnostics. Output-prefix hashes come from native emitted tokens. Reported draft counts live on the golden token; scheduled shapes only describe the corresponding step.",
            "input_token_prefix_sha256": TARGET, "examined_output_positions": 32,
            "selected": a, "alternative": b,
            "first_different_output_position": different[0]["position"] if different else None,
            "first_difference": {"selected": different[0], "alternative": different[1]} if different else None}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("selected_run", "selected_counters", "alternative_run", "alternative_counters"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(comparison(**vars(a)), indent=2))
