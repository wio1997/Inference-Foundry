"""Reapply the accepted mixed-frame-gap model to the selected cold-64K run."""

import argparse
import ast
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sqlite3


def read_frames(accepted, decode_points):
    data = json.loads(accepted.read_bytes())
    phase, = (row for row in data["phase_checks"]
              if row["input_tokens"] == 65536 and row["phase"] == "formal")
    assert (phase["successful"], phase["output_tokens"], phase["max_concurrency"]) == (32, 1024, 16)
    assert phase["exact_actual_inputs_match_shared_dataset"]
    assert not phase["steady_activity"]["observed_activity"]
    details = accepted.parent / phase["details"]
    raw = details.read_bytes()
    assert sha256(raw).hexdigest() == phase["details_sha256"]
    with ExitStack() as stack:
        dbs = {}
        rows = []
        for line in raw.splitlines():
            request = json.loads(line)
            assert (request["success"], request["input_tokens"], request["output_tokens"]) == (
                True, 65536, 1024
            )
            name = request["db_name"]
            assert Path(name).name == name
            if name not in dbs:
                path = details.parent / "db_data" / name
                database_uri = path.resolve(strict=True).as_uri() + "?mode=ro"
                dbs[name] = stack.enter_context(closing(sqlite3.connect(database_uri, uri=True)))
            reference = request["time_points"]
            if isinstance(reference, str):
                reference = ast.literal_eval(reference)
            series = tuple(map(float, decode_points(dbs[name], reference["__db_ref__"])))
            assert len(series) >= 3 and all(a <= b for a, b in zip(series, series[1:]))
            rows.append(series)
    assert len(rows) == 32
    zero = min(row[0] for row in rows)
    return [tuple(time - zero for time in row) for row in rows], phase["details_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "targets", "replay", "timeline"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    accepted_digest = sha256(args.accepted.read_bytes()).hexdigest()
    assert accepted_digest == "1f375085a35bdd3b5020cf7c454f600d110ecbf2eab2d5d8d63a7fa6e4dffeb5"
    replay = run_path(str(args.replay))
    requests, details_digest = read_frames(args.accepted, run_path(str(args.timeline))["load_times"])
    references, = (row["metrics"] for row in json.loads(args.targets.read_bytes())["profiles"]
                   if row["input_tokens"] == 65536)
    keys = replay["TARGET_METRICS"]
    targets = {key: references[key]["fusion_target"] for key in keys}
    gaps = replay["mixed_gaps"](requests)
    longest = max(end - start for start, end, _ in gaps)

    def evaluate(cap):
        metrics = replay["calculate"](requests, gaps, cap)
        passed = {key: (metrics[key] >= targets[key] if key == "output_tps"
                        else metrics[key] <= targets[key]) for key in keys}
        return {"cap_s": cap, **metrics, "passed": passed}

    original = evaluate(longest)
    for key in keys:
        tolerance = 0.001 if key == "output_tps" else 0.051
        assert abs(original[key] - references[key]["fusion_measured"]) < tolerance
    throughput = replay["find_cap"](lambda cap: evaluate(cap)["passed"]["output_tps"], longest)
    all_metrics = replay["find_cap"](lambda cap: all(evaluate(cap)["passed"].values()), longest)
    limits = (0.1, 0.25, 0.5, 0.75, 1.0)
    counts = {str(limit): sum(end - start > limit for start, end, _ in gaps)
              for limit in limits}
    print(json.dumps({
        "scope": "Fixed-order client-clock replay of observed mixed no-frame intervals.",
        "accepted_phases_sha256": accepted_digest,
        "details_sha256": details_digest,
        "targets_sha256": sha256(args.targets.read_bytes()).hexdigest(),
        "replay_source_sha256": sha256(args.replay.read_bytes()).hexdigest(),
        "timeline_source_sha256": sha256(args.timeline.read_bytes()).hexdigest(),
        "mixed_gap_count": len(gaps), "gap_counts_over_s": counts,
        "original": original,
        "throughput_only_cap": None if throughput is None else evaluate(throughput),
        "joint_cap": None if all_metrics is None else evaluate(all_metrics),
        "if_all_mixed_silence_deleted": evaluate(0.0),
    }, indent=2))


if __name__ == "__main__":
    main()
