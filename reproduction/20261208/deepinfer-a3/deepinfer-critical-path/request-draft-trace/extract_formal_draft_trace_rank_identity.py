"""Bind the diagnostic counters to the exact cold128K formal client window."""

from hashlib import sha256
import json
from pathlib import Path
import sys


def summarize(run):
    phase_path = run / "aisbench/formal_131072_validated.json"
    raw = phase_path.read_bytes()
    phase = json.loads(raw)
    if not phase["steady_activity_passed"] or not phase["request"]["exact_actual_inputs_match_shared_dataset"]:
        raise ValueError("The diagnostic window is not a complete steady cold128K run")
    start, stop = (phase["timing"][name] for name in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    rows, trace_sources = [], {}
    for path in sorted((run / "request-draft-trace").glob("request-drafts-*.jsonl")):
        data = path.read_bytes()
        trace_sources[path.name] = sha256(data).hexdigest()
        for line in data.splitlines():
            row = json.loads(line)
            when = row["finished_wall_epoch_ns"] / 1e9
            if start <= when <= stop + 0.020 and row["output_tokens"] == 1024:
                row["completion_seconds_after_first_submit"] = when - start
                rows.append(row)
    rank_requests = {(row["rank"], row["request_id_sha256"]) for row in rows}
    if len(rows) != 32 or len(rank_requests) != 32:
        raise ValueError("The formal request trace does not contain exactly 32 valid completions")
    rows.sort(key=lambda row: row["completion_seconds_after_first_submit"])
    return {
        "scope": "Diagnostic run only. RequestOutput counts are emitted once at completion, after removing the golden token per sampled verification round.",
        "formal_validation_sha256": sha256(raw).hexdigest(),
        "engine_trace_sha256": trace_sources,
        "prompt_prefix_hashes_unique": len({row["prompt_token_prefix_sha256"] for row in rows}) == 32
        and all(row["prompt_token_prefix_sha256"] for row in rows),
        "requests": rows,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1]).resolve(strict=True)), indent=2))
