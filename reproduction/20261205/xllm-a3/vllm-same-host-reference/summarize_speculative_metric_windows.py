"""Measure draft-counter deltas for samples contained in an accepted window."""

import argparse
import hashlib
import json
from pathlib import Path


COUNTERS = ("draft_rounds", "proposed_tokens", "accepted_tokens")


def read_samples(path):
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines if line.endswith(b"\n")]
    return [row for row in rows if "counters" in row], hashlib.sha256(raw).hexdigest()


def summarize_window(phase, samples):
    boundary = phase["SQLite_timestamp_contract"]
    begin = boundary["SQLite_first_request_wall"]
    end = boundary["SQLite_last_request_wall"]
    ordered = sorted(
        (row for row in samples if begin <= row["started_utc_epoch_s"] <= row["finished_utc_epoch_s"] <= end),
        key=lambda row: row["started_utc_epoch_s"],
    )
    result = {"input_tokens": phase["input_tokens"], "phase": phase["phase"], "contained_samples": len(ordered)}
    if len(ordered) < 2:
        return {**result, "status": "insufficient_contained_samples"}
    reference_series = ordered[0]["series"]
    if any(row["series"] != reference_series for row in ordered):
        return {**result, "status": "counter_series_changed"}
    if any(after["counters"][key] < before["counters"][key]
           for before, after in zip(ordered, ordered[1:]) for key in COUNTERS):
        return {**result, "status": "counter_reset_observed"}
    first, last = ordered[0], ordered[-1]
    delta = {key: last["counters"][key] - first["counters"][key] for key in COUNTERS}
    if not delta["draft_rounds"] or not delta["proposed_tokens"] or delta["accepted_tokens"] > delta["proposed_tokens"]:
        return {**result, "status": "insufficient_or_inconsistent_counter_delta", "counter_delta": delta}
    measured_s = last["started_utc_epoch_s"] - first["finished_utc_epoch_s"]
    return {
        **result,
        "status": "contained_window_counter_delta",
        "sample_interval_inner_coverage_s": measured_s,
        "accepted_phase_duration_s": end - begin,
        "counter_delta": delta,
        "proposed_tokens_per_draft": delta["proposed_tokens"] / delta["draft_rounds"],
        "accepted_tokens_per_draft": delta["accepted_tokens"] / delta["draft_rounds"],
        "accepted_fraction_of_proposals": delta["accepted_tokens"] / delta["proposed_tokens"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted_phases", type=Path)
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()
    phase_data = args.accepted_phases.read_bytes()
    receipt = json.loads(phase_data)
    if receipt["engine"] != "vllm":
        parser.error("Expected the vLLM runtime's accepted phase receipt")
    samples, sample_sha = read_samples(args.samples)
    summary = [summarize_window(phase, samples) for phase in receipt["phase_checks"]]
    print(json.dumps({
        "boundary": "Counters are differences between HTTP snapshots wholly within the retained client timing window.",
        "limitation": "Partial-window deltas do not reconstruct all draft work for a phase.",
        "accepted_phases_sha256": hashlib.sha256(phase_data).hexdigest(),
        "counter_samples_sha256": sample_sha,
        "windows": summary,
    }, indent=2))


if __name__ == "__main__":
    main()
