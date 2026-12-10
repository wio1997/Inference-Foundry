"""Partition admitted mixed gaps at the initial wave's last first token."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


PROFILE = 131072
ACCEPTED = "b6ecccedc7dda2e70628c3e1c647a1dc793c19ab4312241af4c67cc4b71e748c"
TARGETS = "f48b36767348322d94e27e5ffdeca4e1b678ea334973276725553a814627c848"


def audit(accepted, matrix_path, replay, formal, timeline, accepted_pin=ACCEPTED, target_pin=TARGETS, profile=PROFILE):
    target_bytes = matrix_path.read_bytes()
    assert sha256(target_bytes).hexdigest() == target_pin
    reference, = (p["metrics"] for p in json.loads(target_bytes)["profiles"] if p["input_tokens"] == profile)
    goals = {key: value["fusion_target"] for key, value in reference.items()}
    rows, digest = formal(accepted, timeline, profile)
    assert digest == accepted_pin and len(rows) == 32

    ordered = sorted(rows.values(), key=lambda times: times[0])
    start = ordered[0][0]
    requests = [tuple(t - start for t in row) for row in ordered]
    boundary = max(row[1] for row in requests[:16])
    gaps = replay["mixed_gaps"](requests)
    early = [gap for gap in gaps if gap[1] <= boundary]
    late = [gap for gap in gaps if gap[0] >= boundary]
    assert len(early) + len(late) == len(gaps)

    original = replay["calculate"](requests, [], 0)
    assert abs(original["output_tps"] - reference["output_tps"]["fusion_measured"]) < 0.001
    for key in goals.keys() - {"output_tps"}:
        assert abs(original[key] - reference[key]["fusion_measured"]) < 0.051

    def summary(selected):
        def at(cap):
            measured = replay["calculate"](requests, selected, cap)
            passed = {key: (measured[key] >= goal if key == "output_tps" else measured[key] <= goal)
                      for key, goal in goals.items()}
            return {"cap_s": cap, **measured, "passed": passed}

        largest = max(end - begin for begin, end, _ in selected)
        cap = replay["find_cap"](lambda val: all(at(val)["passed"].values()), largest)
        return {"mixed_gaps": len(selected), "longest_observed_gap_s": largest,
                "all_selected_mixed_silence_deleted": at(0),
                "largest_cap_for_all_five": at(cap) if cap is not None else None}

    return {
        "scope": "Conditional client time-axis replay; only the mixed part of selected no-frame intervals is removed. Request order, token counts and all other time remain fixed. Gaps are not attributed to a device component.",
        "input_tokens": profile, "accepted_phases_sha256": digest, "joint_targets_sha256": target_pin,
        "first_wave_last_first_token_s": boundary, "original": original, "targets": goals,
        "before_initial_wave_finished_prefill": summary(early),
        "after_initial_wave_finished_prefill": summary(late),
        "whole_window": summary(gaps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "matrix", "replay", "formal", "timeline"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--accepted-sha256", default=ACCEPTED)
    parser.add_argument("--targets-sha256", default=TARGETS)
    parser.add_argument("--profile", type=int, choices=(32768, 65536, 131072, 262144), default=PROFILE)
    args = parser.parse_args()
    print(json.dumps(audit(args.accepted, args.matrix, run_path(str(args.replay)),
                           run_path(str(args.formal))["formal"], run_path(str(args.timeline))["load_times"],
                           args.accepted_sha256, args.targets_sha256, args.profile),
                     indent=2))
