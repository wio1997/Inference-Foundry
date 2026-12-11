"""Compare cold-64K attempts without promoting compile-affected measurements."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean, median


def read_attempt(validation, reader, load_times, intervals):
    evidence = validation.read_bytes()
    doc = json.loads(evidence)
    request = doc["request"]
    assert (request["phase"], request["input_tokens"], request["output_tokens"], request["successful"],
            request["max_concurrency"]) == ("formal", 65536, 1024, 32, 16)
    assert request["exact_actual_inputs_match_shared_dataset"]
    assert doc["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
    assert doc["timing"]["SQLite_contained_by_CLI_wall"]
    predictions = {}
    streams = reader(validation.parent, request, load_times, predictions)
    order = sorted(streams, key=lambda key: streams[key][0])
    first, refill = order[:16], order[16:]
    origin = streams[order[0]][0]
    duration = max(row[-1] for row in streams.values()) - origin
    assert abs(duration - request["duration_s"]) < .001

    def cohort(keys):
        rows = [streams[key] for key in keys]
        ttft = [row[1] - row[0] for row in rows]
        post_first = [row[-1] - row[1] for row in rows]
        return {"count": len(rows), "mean_ttft_s": mean(ttft), "median_ttft_s": median(ttft),
                "max_ttft_s": max(ttft), "mean_post_first_s": mean(post_first),
                "median_post_first_s": median(post_first), "max_post_first_s": max(post_first)}

    row = {"receipt_sha256": sha256(evidence).hexdigest(), "steady_activity_passed": doc["steady_activity_passed"],
           "compiler_artifact_changes": len(doc["changed_compile_artifacts"]), "duration_s": duration,
           "first_refill_s": streams[refill[0]][0] - origin,
           "client_intervals_s": intervals(streams, streams[refill[0]][0]),
           "initial_16": cohort(first), "refill_16": cohort(refill)}
    return row, streams, set(first), predictions


def compare(control, candidate, reader, timeline, phase_tools):
    read = run_path(str(reader))["read_streams"]
    times = run_path(str(timeline))["load_times"]
    intervals = run_path(str(phase_tools))["client_intervals"]
    base, a, first_a, output_a = read_attempt(control, read, times, intervals)
    changed, b, first_b, output_b = read_attempt(candidate, read, times, intervals)
    assert a.keys() == b.keys()
    return {"scope": "Matched SSE streams, split at the first refill. Qualification is per attempt.",
            "control": base, "candidate": changed,
            "matched_frozen_inputs": len(a), "matched_initial_wave": len(first_a & first_b),
            "identical_rendered_outputs": sum(output_a[key] == output_b[key] for key in a)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "reader", "timeline", "phase_tools"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
