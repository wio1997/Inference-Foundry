"""Identify missing formal tiers for the pinned xLLM cold workload."""

import argparse
import json
from pathlib import Path


PROFILES = (32768, 65536, 131072, 262144)
ENGINE = "9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc"


def read_boundaries(path):
    result = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("phase") == "formal" and row.get("stage") in ("before_CLI", "after_CLI"):
                result[row["input_tokens"]] = row["stage"]
    return result


def qualifying_receipt(path, length):
    try:
        record = json.loads(path.read_text())
        requests = record["request"]
        return (
            requests["phase"] == "formal"
            and (requests["input_tokens"], requests["output_tokens"], requests["successful"], requests["max_concurrency"])
            == (length, 1024, 32, 16)
            and requests["exact_actual_inputs_match_shared_dataset"] is True
            and record["steady_activity_passed"] is True
            and record["xllm_counters"]["zero_prefix_hits_with_expected_admissions"] is True
            and record["timing"]["SQLite_contained_by_CLI_wall"] is True
        )
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
        return False


def plan(run, parent_terminal, phase_seconds, campaign_seconds):
    if (run / "build.sha256").read_text().split()[0] != ENGINE:
        raise ValueError("The recovered run is outside the pinned engine")
    aisbench = run / "aisbench"
    scope = read_boundaries(aisbench / "phase_boundaries.jsonl")
    tiers = []
    for length in PROFILES:
        if qualifying_receipt(aisbench / f"formal_{length}_validated.json", length):
            status = "qualified"
        elif not parent_terminal and scope.get(length) == "before_CLI":
            status = "running"
        else:
            status = "missing"
        tiers.append({"input_tokens": length, "state": status})
    return {
        "engine_sha256": ENGINE,
        "can_start_recovery": parent_terminal and any(t["state"] == "missing" for t in tiers),
        "phase_limit_seconds": phase_seconds,
        "campaign_limit_seconds": campaign_seconds,
        "tiers": tiers,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parent-terminal", action="store_true")
    parser.add_argument("--phase-seconds", type=int, required=True)
    parser.add_argument("--campaign-seconds", type=int, required=True)
    args = parser.parse_args()
    if not 5400 <= args.phase_seconds <= 14400 or not args.phase_seconds <= args.campaign_seconds <= 57600:
        parser.error("Expected an extended but bounded phase and campaign window")
    print(json.dumps(plan(args.run, args.parent_terminal, args.phase_seconds, args.campaign_seconds), indent=2))
