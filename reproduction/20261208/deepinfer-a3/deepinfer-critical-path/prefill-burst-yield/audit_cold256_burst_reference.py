"""Evaluate the qualified zero-limit arm against the selected historical window."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median

PROFILE = 262144
SELECTED_RECEIPT = "88fcdcba02995328a1d6baa0b1e004c30a1dbb366fffa4b1b7ad1c6060fcb5f4"
FIXED_ANSWERS = "de95a97ae3dd720967aaa22c0742bfbc99ccaf8433c73fe16df116fd51ea533b"
EXPECTED_RUNTIME = {
    "sha256": "6120bf6efb775b0f75f5ce3fcce6816ca7772ca8b95957e6b978059fb228ca84",
    "min_ready": 0, "slot_vote": True, "any": 8, "regular": 70,
    "max_consecutive_prefill_steps": 0,
}


def phase_seconds(streams):
    changes = defaultdict(lambda: [0, 0])
    for start, first, *frames in streams:
        end = frames[-1]
        changes[start][0] += 1
        changes[first][0] -= 1
        changes[first][1] += 1
        changes[end][1] -= 1
    states = (("idle", "stream_only"), ("pre_first_only", "mixed"))
    durations = {key: 0.0 for row in states for key in row}
    last = min(changes)
    waiting = streaming = 0
    for time, (pending_delta, stream_delta) in sorted(changes.items()):
        durations[states[waiting > 0][streaming > 0]] += time - last
        waiting += pending_delta
        streaming += stream_delta
        if min(waiting, streaming) < 0 or waiting + streaming > 16:
            raise ValueError("The SQLite event timeline exceeds the C16 contract")
        last = time
    if waiting or streaming:
        raise ValueError("The SQLite event timeline did not close")
    return durations


def compare(job, selected, pair_tools, stream_tools, timeline, gap_tools, scheduler_tools, cadence_tools):
    proof = json.loads((job / "arm-0-runtime.json").read_bytes())
    if proof != EXPECTED_RUNTIME:
        raise ValueError("The candidate did not enable the exact zero-limit runtime")
    run = Path((job / "arm-0/active-run.path").read_text().strip()).resolve(strict=True)
    scheduler = run_path(str(scheduler_tools))
    stream = run_path(str(stream_tools))["read_streams"]
    clock = run_path(str(timeline))["load_times"]
    measure = run_path(str(gap_tools))["measure"]
    tools = (stream, clock, measure, scheduler["snapshots"], scheduler["sampled_windows"],
             run_path(str(cadence_tools))["LOG"])
    evaluated = run_path(str(pair_tools))
    after, metrics = evaluated["arm"](run, job / "arm-0-sqlite.json", tools)

    chosen = selected / f"aisbench/formal_{PROFILE}_validated.json"
    raw = chosen.read_bytes()
    if sha256(raw).hexdigest() != SELECTED_RECEIPT or sha256(
        (selected / f"fixed-answer-{PROFILE}.json").read_bytes()
    ).hexdigest() != FIXED_ANSWERS:
        raise ValueError("The comparison does not use the selected earlier window")
    previous = json.loads(raw)
    before = stream(chosen.parent, previous["request"], clock)
    if after.keys() != before.keys() or len(after) != 32:
        raise ValueError("The current control differs from the prior 32 frozen inputs")

    wave = [set(sorted(window, key=lambda key: window[key][0])[:16]) for window in (before, after)]
    reference_tps = evaluated["BASELINE"]
    vllm_tps = evaluated["VLLM"]
    prior_seconds = phase_seconds(before.values())
    current_seconds = phase_seconds(after.values())
    prior_duration = sum(prior_seconds.values())
    current_duration = sum(current_seconds.values())
    if abs(reference_tps - 32768 / prior_duration) > 0.000001:
        raise ValueError("The historical score does not reproduce")
    if abs(metrics["output_tps"] - 32768 / current_duration) > 0.000001:
        raise ValueError("The current score does not reproduce")
    return {
        "scope": "Same host and frozen input contract. Historical selected recipe and the independently qualified "
                 "zero-limit arm from the new experimental build. Threshold effect requires the paired 16-limit arm.",
        "reference_receipt_sha256": SELECTED_RECEIPT,
        "selected_reference_tps": reference_tps,
        "matched_vllm_tps": vllm_tps,
        "matched_inputs": len(after),
        "matched_initial_wave": len(wave[0] & wave[1]),
        "paired_median_time_to_first_frame_delta_seconds": median(
            (after[key][1] - after[key][0]) - (before[key][1] - before[key][0]) for key in after
        ),
        "paired_median_post_first_frame_delta_seconds": median(
            (after[key][-1] - after[key][1]) - (before[key][-1] - before[key][1]) for key in after
        ),
        "selected_reference_phase_seconds": prior_seconds,
        "zero_limit_phase_seconds": current_seconds,
        "zero_limit_new_build": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("job", "selected", "pair_tools", "stream_tools", "timeline",
             "gap_tools", "scheduler_tools", "cadence_tools")
    for name in names:
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
