"""Check the qualified owner-count split pair against frozen request identity."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median

PROFILE = 32768
FIXED = "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"
TARGET = 618.521008247063
SELECTED_TPS = 473.05954839020836


def accepted_run(stage, read_formal, load_times, measure):
    if (stage / "formal.exit").read_text().strip() != "0":
        raise ValueError("The stage formal job did not complete")
    fixed_raw = (stage / f"fixed-answer-{PROFILE}.json").read_bytes()
    fixed = json.loads(fixed_raw)
    if sha256(fixed_raw).hexdigest() != FIXED:
        raise ValueError("The fixed answers differ from the selected reference")
    if (len(fixed["cases"]), len(fixed["short_controls"])) != (16, 2) or not all(
        value["exact_rendered_answer"] for key in ("cases", "short_controls") for value in fixed[key]
    ):
        raise ValueError("The quality receipt is incomplete")
    accepted, = sorted((stage / "runtime/results/sglang").glob("*/accepted_phases.json"))
    records = {p["phase"]: p for p in json.loads(accepted.read_bytes())["phase_checks"] if p["input_tokens"] == PROFILE}
    for name, count in (("warmup", 16), ("formal", 32)):
        value = records[name]
        if (value["successful"], value["output_tokens"], value["max_concurrency"]) != (count, 1024, 16) or not (
            value["exact_actual_inputs_match_shared_dataset"] and not value["steady_activity"]["observed_activity"]
        ):
            raise ValueError(f"Unexpected input, output, concurrency or compile activity in {name}")
    streams, hashed = read_formal(accepted, load_times, PROFILE)
    return streams, {"accepted_receipt_sha256": hashed, **measure(tuple(streams.values()), TARGET)}


def compare(control, treatment, read_formal, load_times, measure):
    a, before = accepted_run(control, read_formal, load_times, measure)
    b, after = accepted_run(treatment, read_formal, load_times, measure)
    if a.keys() != b.keys() or len(a) != 32:
        raise ValueError("The two stages did not send the same 32 frozen inputs")
    wave_a = set(sorted(a, key=lambda key: a[key][0])[:16])
    wave_b = set(sorted(b, key=lambda key: b[key][0])[:16])
    first_tokens = [(b[k][1]-b[k][0]) - (a[k][1]-a[k][0]) for k in wave_a & wave_b]
    post_first = [(b[k][-1]-b[k][1]) - (a[k][-1]-a[k][1]) for k in a]
    return {"scope": "Two verified same-host cold32K client windows. The prepared launch proof is required to attribute the comparison to epilogue splits.",
            "reference_output_tps": SELECTED_TPS,
            "same_frozen_inputs": len(a), "same_initial_wave_count": len(wave_a & wave_b),
            "matched_initial_ttft_median_delta_seconds": median(first_tokens) if first_tokens else None,
            "matched_post_first_median_delta_seconds": median(post_first),
            "control": before, "treatment": after}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "treatment", "stream_tools", "timeline", "gap_tools"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare(args.control, args.treatment,
                     run_path(str(args.stream_tools))["formal"], run_path(str(args.timeline))["load_times"],
                     run_path(str(args.gap_tools))["measure"])
    print(json.dumps(result, indent=2))
