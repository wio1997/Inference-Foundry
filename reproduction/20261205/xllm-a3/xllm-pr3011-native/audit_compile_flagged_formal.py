"""Independently recompute a retained xLLM formal window with compile activity."""

import ast
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys


def inspect(run, tools, length):
    sys.path.insert(0, str(tools))
    from analyze_stream_timeline import load_times

    attempt = run / "aisbench/compile_flagged_attempts" / f"formal_{length}_try1"
    validation = attempt / f"formal_{length}_validated.json"
    source = json.loads(validation.read_bytes())
    known = source["request"]
    if source["steady_activity_passed"] or not source["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]:
        raise ValueError("Expected the cold, compile-affected first attempt")
    if not known["exact_actual_inputs_match_shared_dataset"] or known["max_concurrency"] != 16:
        raise ValueError("The frozen input or concurrency contract was not verified")
    details = (attempt / known["details"]).resolve(strict=True)
    details.relative_to(attempt)
    data = details.read_bytes()
    if hashlib.sha256(data).hexdigest() != known["details_sha256"]:
        raise ValueError("The retained request details changed")
    events = defaultdict(lambda: [0, 0])
    count = 0
    with ExitStack() as resources:
        databases = {}
        for line in data.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (row["success"], row["input_tokens"], row["output_tokens"]) != (True, length, 1024):
                raise ValueError("An actual request was not full length")
            db = (details.parent / "db_data" / row["db_name"]).resolve(strict=True)
            db.relative_to(attempt)
            if db not in databases:
                databases[db] = resources.enter_context(closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)))
            pointer = row["time_points"]
            if isinstance(pointer, str):
                pointer = ast.literal_eval(pointer)
            when = load_times(databases[db], pointer["__db_ref__"])
            events[when[0]][0] += 1
            events[when[1]][0] -= 1
            events[when[1]][1] += 1
            events[when[-1]][1] -= 1
            count += 1
    if count != 32:
        raise ValueError("The retained phase must contain 32 requests")
    wall = dict(mixed=0.0, waiting_only=0.0, streaming_only=0.0, idle=0.0)
    waiting = streaming = peak = 0
    before = min(events)
    for time, (wait_delta, stream_delta) in sorted(events.items()):
        state = ("mixed" if waiting and streaming else "waiting_only" if waiting else
                 "streaming_only" if streaming else "idle")
        wall[state] += time - before
        waiting += wait_delta
        streaming += stream_delta
        peak = max(peak, waiting + streaming)
        before = time
    duration = max(events) - min(events)
    timing = source["timing"]
    if waiting or streaming or peak != 16 or not timing["SQLite_contained_by_CLI_wall"]:
        raise ValueError("The request timeline does not match the formal client window")
    if not math.isclose(duration, timing["duration_s"], abs_tol=.001):
        raise ValueError("Recomputed wall time differs from the original SQLite validation")
    score = count * 1024 / duration
    if not math.isclose(score, known["output_tokens_per_s"], abs_tol=.001):
        raise ValueError("Recomputed throughput differs from the stored diagnostic")
    changes = source["changed_compile_artifacts"]
    return {
        "input_tokens": length,
        "full_length_requests": count,
        "output_tokens_per_request": 1024,
        "peak_client_concurrency": peak,
        "zero_prefix_hits_confirmed": True,
        "duration_s": duration,
        "formal_window_output_tps": score,
        "client_wall_by_state_s": wall,
        "metrics_ms": {name: value for name, value in source["aisbench"].items() if name.endswith("_ms")},
        "compile_changes": len(changes),
        "device_binaries_changed": dict(Counter(Path(path).name for path in changes if path.endswith(".npubin"))),
        "validated_sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
        "details_sha256": known["details_sha256"],
        "valid_steady_formal_score": False,
    }


if __name__ == "__main__":
    run, tools, length = sys.argv[1:]
    print(json.dumps(inspect(Path(run).resolve(strict=True), Path(tools).resolve(strict=True), int(length)), indent=2))
