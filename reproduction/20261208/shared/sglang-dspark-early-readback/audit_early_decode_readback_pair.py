"""Independently compare the same-host native and early DSpark readback arms."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import shlex
from statistics import mean, quantiles

from audit_early_decode_readback import audit as audit_arm


LAUNCH_FILES = {"launch.sh", "launch-review.json", "name"}


def normalized_launch(stage, mode):
    args = [arg.replace(f"{stage}/", "<ARM>/") for arg in shlex.split((stage / "launch.sh").read_text())]
    args[args.index("--name") + 1] = "<NAME>"
    label, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[label] = "task18.run=<NAME>"
    option = f"SGLANG_TASK18_DECODE_READBACK={mode}"
    assert args.count(option) == 1
    pos = args.index(option)
    assert pos > 0 and args[pos - 1] == "-e"
    args[pos] = "SGLANG_TASK18_DECODE_READBACK=<MODE>"
    return args


def manifest(stage):
    entries = {}
    for line in (stage / "inputs.sha256").read_text().splitlines():
        value, name = line.split(maxsplit=1)
        assert name not in entries
        entries[name] = value
    return entries


def verify_pair_scope(native, early):
    assert normalized_launch(native, "native") == normalized_launch(early, "early")
    a, b = manifest(native), manifest(early)
    diff = {name for name in a.keys() | b.keys() if a.get(name) != b.get(name)}
    assert diff == LAUNCH_FILES, f"Additional staged files changed: {sorted(diff ^ LAUNCH_FILES)}"
    for stage, entries in ((native, a), (early, b)):
        for name in diff:
            assert sha256((stage / name).read_bytes()).hexdigest() == entries[name]
    return {"common_manifest_entries": len(a) - len(diff),
            "changed_manifest_entries": sorted(diff), "only_launch_option_changed": "SGLANG_TASK18_DECODE_READBACK"}


def client_metrics(streams):
    wall = max(t[-1] for t in streams.values()) - min(t[0] for t in streams.values())
    ttft = [(t[1] - t[0]) * 1000 for t in streams.values()]
    tpot = [(t[-1] - t[1]) * 1000 / 1023 for t in streams.values()]
    return {"wall_s": wall, "tps": 32768 / wall,
            "mean_ttft_ms": mean(ttft), "p99_ttft_ms": quantiles(ttft, n=100, method="inclusive")[98],
            "mean_tpot_ms": mean(tpot), "p99_tpot_ms": quantiles(tpot, n=100, method="inclusive")[98]}


def audit(pair, tools):
    assert (pair / "pair.exit").read_text().strip() == "0"
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    streams, receipts, stages, bindings = {}, {}, {}, {}
    for mode in ("native", "early"):
        job = pair / mode
        report = audit_arm(job)
        assert report["mode"] == mode
        stage = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
        stage.relative_to(job)
        stages[mode] = stage
        binding = json.loads((job / "source-binding.json").read_bytes())
        bindings[mode] = {key: binding[key] for key in ("scheduler_sha256", "worker_sha256", "control_accepted_sha256")}
        accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
        load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
        rows, digest = reader(accepted, load_times, 65536)
        assert digest == report["accepted_phases_sha256"] and len(rows) == 32
        metrics = client_metrics(rows)
        timing, = (v["SQLite_timestamp_contract"] for v in json.loads(accepted.read_bytes())["phase_checks"]
                   if v["phase"] == "formal")
        assert abs(timing["duration_s"] - metrics["wall_s"]) < 0.001
        streams[mode] = rows
        receipts[mode] = {**report, **metrics}

    assert bindings["native"] == bindings["early"]
    control, candidate = (streams[mode] for mode in ("native", "early"))
    assert control.keys() == candidate.keys()
    assert {key for key in sorted(control, key=lambda key: control[key][0])[:16]} == {
        key for key in sorted(candidate, key=lambda key: candidate[key][0])[:16]}
    assert receipts["native"]["fixed_answer_sha256"] == receipts["early"]["fixed_answer_sha256"]
    scope = verify_pair_scope(stages["native"], stages["early"])
    return {"scope": "Same-host 64K, C16, 1024-token output, native then early readback. Per-request metrics come from retained SQLite.",
            "matched_requests": 32, "matched_initial_wave": 16,
            "launch_scope": scope, "binding": bindings["native"],
            "native": receipts["native"], "early": receipts["early"],
            "early_relative_tps_percent": (receipts["early"]["tps"] / receipts["native"]["tps"] - 1) * 100}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("tools", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pair.resolve(strict=True), args.tools), indent=2, allow_nan=False))
