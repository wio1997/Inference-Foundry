"""Compare frozen requests and decompose time using the native SQLite receipts."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median


CONTROL = {
    "warmup": "e143f36c66c40221d909de0ff64c32deefd9a4e729c9ad3add4d04ec687c6bf5",
    "formal": "88fcdcba02995328a1d6baa0b1e004c30a1dbb366fffa4b1b7ad1c6060fcb5f4",
}
FIXED = "de95a97ae3dd720967aaa22c0742bfbc99ccaf8433c73fe16df116fd51ea533b"


def load_run(run, phase, count, load_times, read_streams, phase_seconds):
    root = run / "aisbench"
    raw = (root / f"{phase}_262144_validated.json").read_bytes()
    receipt = json.loads(raw)
    req = receipt["request"]
    actual = tuple(req[k] for k in ("input_tokens", "phase", "successful", "output_tokens", "max_concurrency"))
    if actual != (262144, phase, count, 1024, 16) or not req["exact_actual_inputs_match_shared_dataset"]:
        raise ValueError(f"Unexpected request identity or benchmark contract: {actual}")
    if not receipt["steady_activity_passed"] or receipt["compile_markers"] or receipt["changed_compile_artifacts"]:
        raise ValueError("Compilation detected in the selected window")
    times = read_streams(root, req, load_times, expected_count=count)
    states = phase_seconds(times.values())
    duration = sum(states.values())
    timing = receipt["timing"]
    if timing["observed_peak_concurrency"] != 16 or not math.isclose(duration, timing["duration_s"], abs_tol=1e-6):
        raise ValueError("The SQLite wall clock or peak did not reproduce")
    if phase == "formal":
        fixed = sha256((run / "fixed-answer-262144.json").read_bytes()).hexdigest()
        if fixed != FIXED:
            raise ValueError("Fixed answers differ from the selected 16+2 receipt")
    return times, {
        "receipt_sha256": sha256(raw).hexdigest(),
        "duration_s": duration,
        "output_tps": count * 1024 / duration,
        "state_seconds": states,
        "latency_ms": receipt.get("aisbench", {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "timeline", "streams", "phases"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--phase", choices=tuple(CONTROL), required=True)
    args = parser.parse_args()
    helpers = (run_path(str(args.timeline))["load_times"], run_path(str(args.streams))["read_streams"],
               run_path(str(args.phases))["phase_seconds"])
    count = 16 if args.phase == "warmup" else 32
    a, control = load_run(args.control, args.phase, count, *helpers)
    b, candidate = load_run(args.candidate, args.phase, count, *helpers)
    if control["receipt_sha256"] != CONTROL[args.phase] or a.keys() != b.keys():
        raise ValueError("Control receipt or frozen request identities differ from the prior window")
    waves = [set(sorted(points, key=lambda k: points[k][0])[:16]) for points in (a, b)]
    print(json.dumps({
        "phase": args.phase, "scope": "Client timing and request identity on the same 910C node",
        "identical_frozen_inputs": len(a), "matched_initial_16": len(waves[0] & waves[1]),
        "control": control, "candidate": candidate,
        "tps_change_fraction": candidate["output_tps"] / control["output_tps"] - 1,
        "candidate_minus_control_seconds": {name: candidate["state_seconds"][name] - value
                                              for name, value in control["state_seconds"].items()},
        "paired_median_ttft_delta_s": median((b[k][1] - b[k][0]) - (a[k][1] - a[k][0]) for k in a),
        "paired_median_post_first_delta_s": median((b[k][-1] - b[k][1]) - (a[k][-1] - a[k][1]) for k in a),
    }, indent=2))


if __name__ == "__main__":
    main()
