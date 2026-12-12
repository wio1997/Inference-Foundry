"""Qualify the pure-prefill candidate against the immediately preceding pair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import shlex

from audit_c256_two_wave_client_windows import audit as windows
from audit_c256_two_waves_pair import observed_hits
from audit_early_decode_readback_pair import client_metrics
from audit_tp4_adaptive_pair_timeline import phases
from stage_c256_pure_prefill_wave_trial import DP_ATTENTION, SCHEDULER
from stage_c256_prefill_two_waves import WRAPPER
from stage_fuseep_batch_validation_formal import read_manifest


def normalize(stage):
    name = (stage / "name").read_text().strip()
    return [arg.replace(str(stage), "<ARM>").replace(name, "<NAME>")
            for arg in shlex.split((stage / "launch.sh").read_text())]


def scope(candidate, control):
    a, b = normalize(candidate), normalize(control)
    suffix = f":{DP_ATTENTION}:ro"
    mount, = (value for value in a if value.endswith(suffix))
    pos = a.index(mount)
    assert a[pos - 1] == "-v"
    del a[pos - 1:pos + 1]
    assert a == b
    overlays = set()
    for target in (WRAPPER, SCHEDULER):
        suffix = f":{target}:ro"
        path, = (v.removeprefix("<ARM>/")[:-len(suffix)] for v in a if v.startswith("<ARM>/") and v.endswith(suffix))
        overlays.add(path)
    overlays.add(mount.removeprefix("<ARM>/")[:-len(f":{DP_ATTENTION}:ro")])
    one, two = [read_manifest(stage / "inputs.sha256") for stage in (candidate, control)]
    delta = {k for k in one.keys() | two.keys() if one.get(k) != two.get(k)}
    assert delta == {"launch.sh", "launch-review.json", "name"} | overlays
    return {"normalized_launch_differs_only_by_dp_overlay": True, "source_overlays": sorted(overlays)}


def audit(stage, prior, tools, input_tokens=262144):
    assert (stage / "formal.exit").read_text().strip() == "0"
    assert (prior / "pair.exit").read_text().strip() == "0"
    pair = json.loads((prior / "paired.json").read_bytes())
    control = Path((prior / "control.path").read_text().strip()).resolve(strict=True)
    control.relative_to(prior)
    reference = pair["control"]
    fixed = sha256((stage / f"fixed-answer-{input_tokens}.json").read_bytes()).hexdigest()
    assert fixed == reference["fixed_answer_sha256"]
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    raw = json.loads(receipt.read_bytes())
    for kind, count in (("warmup", 16), ("formal", 32)):
        phase, = (p for p in raw["phase_checks"] if p["phase"] == kind)
        assert (phase["input_tokens"], phase["output_tokens"], phase["successful"], phase["max_concurrency"]) == (input_tokens, 1024, count, 16)
        assert not phase["steady_activity"]["observed_activity"] and phase["exact_actual_inputs_match_shared_dataset"]
    clock = phase["SQLite_timestamp_contract"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    hits = observed_hits(log, clock)
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    rows, digest = reader(receipt, run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"], input_tokens)
    metrics = client_metrics(rows)
    assert abs(metrics["wall_s"] - clock["duration_s"]) < .001
    timeline = windows(stage, control, tools, digest, reference["accepted_sha256"], input_tokens)
    return {
        "scope": f"Sequential cold {input_tokens // 1024}K candidates on the same host. The prior pair ran before this candidate; each selected scoring window had no compile evidence.",
        "scope_verification": scope(stage, control), "previous_pair_sha256": sha256((prior / "paired.json").read_bytes()).hexdigest(),
        "candidate": {"metrics": metrics, "accepted_sha256": digest, "fixed_answer_sha256": fixed,
                      "client_phase_seconds": phases(rows), "formal_hits": hits},
        "current_native_control": reference, "current_unrestricted_two_wave": pair["two-wave"],
        "client_activity_of_pure_wave_samples": timeline["sampled_steps_by_client_activity"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "prior", "tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--input-tokens", type=int, choices=(131072, 262144), default=262144)
    args = parser.parse_args()
    print(json.dumps(audit(args.stage.resolve(strict=True), args.prior.resolve(strict=True),
                           args.tools.resolve(strict=True), args.input_tokens), indent=2, allow_nan=False))
