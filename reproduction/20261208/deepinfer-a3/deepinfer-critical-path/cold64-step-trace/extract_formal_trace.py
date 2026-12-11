"""Bind diagnostic counters to a validated formal client window."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def summarize(run, profile=131072):
    phase_path = run / f"aisbench/formal_{profile}_validated.json"
    raw = phase_path.read_bytes()
    phase = json.loads(raw)
    request = phase["request"]
    shape = (request["input_tokens"], request["successful"], request["output_tokens"], request["max_concurrency"])
    if shape != (profile, 32, 1024, 16) or not (
        phase["steady_activity_passed"] and request["exact_actual_inputs_match_shared_dataset"]
    ):
        raise ValueError("The diagnostic window does not match the frozen formal contract")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--profile", type=int, default=131072, choices=(32768, 65536, 131072, 262144))
    args = parser.parse_args()
    print(json.dumps(summarize(args.run.resolve(strict=True), args.profile), indent=2))
