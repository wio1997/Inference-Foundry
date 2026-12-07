"""Combine the retained warm-up evidence with actual xLLM server milestones."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from analyze_xllm_acl_capture_window import analyze as capture_intervals
from analyze_xllm_completion_window import observations, summarize


def audit(run, attempt, timezone):
    validated = attempt / "warmup_65536_validated.json"
    receipt = json.loads(validated.read_bytes())
    request, timing = receipt["request"], receipt["timing"]
    if (
        (request["phase"], request["input_tokens"], request["successful"], request["output_tokens"],
         request["max_concurrency"]) != ("warmup", 65536, 16, 1024, 16)
        or not request["exact_actual_inputs_match_shared_dataset"]
        or not timing["SQLite_contained_by_CLI_wall"]
        or not receipt["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
    ):
        raise ValueError("Unexpected xLLM recovery warm-up contract")
    changed = receipt["changed_compile_artifacts"]
    if not changed or receipt["steady_activity_passed"]:
        raise ValueError("Expected the retained compile-affected attempt")
    server = observations((run / "rank-0.log").read_text(errors="replace"), request, timing, timezone)
    captures = capture_intervals(run, validated, attempt / "phase_boundaries.jsonl", timezone)
    counters = receipt["xllm_counters"]["delta"]
    return {
        "scope": "One compile-affected warm-up. Server completion and counters diagnose the run; it is excluded from performance qualification.",
        "input_tokens": request["input_tokens"],
        "output_tokens": request["output_tokens"],
        "concurrency": request["max_concurrency"],
        "frozen_inputs_exact": True,
        "zero_prefix_hits": True,
        "client_sqlite_duration_s": timing["duration_s"],
        "cli_wall_s": timing["CLI_wall_seconds"],
        "server": summarize(server),
        "compile_artifact_count": len(changed),
        "compile_artifacts_by_filename": dict(Counter(Path(path).name for path in changed)),
        "target_acl_capture": captures,
        "rank0_counter_seconds": {
            name: float(counters[f"speculative_execution_latency_seconds_{name}"])
            for name in ("target", "draft", "validation")
        },
        "rank0_speculative_draft_rounds": int(counters["speculative_num_drafts_total"]),
        "scope_note": "Graph capture intervals are from logs, and do not bound all JIT compile time. "
                      "Rank 0 accumulated counters cannot partition client wall time.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--server-timezone", default="Asia/Shanghai")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.attempt, ZoneInfo(args.server_timezone)), indent=2))
