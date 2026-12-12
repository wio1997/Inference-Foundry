"""Audit a cold 64K native-versus-adaptive pair without diagnostic hooks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import shlex

from audit_early_decode_readback_pair import client_metrics, manifest
from prepare_ascend_ragged_metadata import METADATA_MOUNT, render as render_metadata
from prepare_tp4_adaptive_tier import OPTION
from prepare_tp4_packed_graph import GRAPH_MOUNT, GRAPH_OPTION, render as render_graph
from stage_tp4_adaptive_verification import PLANNER_MOUNT, TABLE_ARG, TABLE_MOUNT, WINDOW_MOUNT


PROOF_SHA = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
EXPECTED_CHANGED = {"launch.sh", "launch-review.json", "name", "overlay/task18_tp4_dspark_planner.py",
                    "runtime/sps-calibration/dspark-sps.json"}


def normalized(stage):
    args = [arg.replace(f"{stage}/", "<ARM>/") for arg in shlex.split((stage / "launch.sh").read_text())]
    args[args.index("--name") + 1] = "<NAME>"
    index, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[index] = "task18.run=<NAME>"
    return args


def verify_scope(control, candidate):
    before, after = normalized(control), normalized(candidate)
    expected = (("-e", "SGLANG_RAGGED_VERIFY_MODE=compact"), ("-e", f"{OPTION}=1"),
                ("-v", f"<ARM>/overlay/task18_tp4_dspark_planner.py:{PLANNER_MOUNT}:ro"))
    relative_window = "overlay/task18_ascend_ragged_window.py"
    window_mount = f"<ARM>/{relative_window}:{WINDOW_MOUNT}:ro"
    expected_changed = set(EXPECTED_CHANGED)
    if window_mount in after:
        expected += (("-v", window_mount),)
        expected_changed.add(relative_window)
    graph_enabled = f"{GRAPH_OPTION}=1" in after
    if graph_enabled:
        expected += (("-e", f"{GRAPH_OPTION}=1"),)
    for flag, value in expected:
        assert after.count(value) == 1 and value not in before
        position = after.index(value)
        assert position > 0 and after[position - 1] == flag
        del after[position - 1:position + 1]
    tail = f" {TABLE_ARG} {TABLE_MOUNT}"
    assert after[-1].endswith(tail)
    after[-1] = after[-1][:-len(tail)]
    assert after == before, "The native and candidate launch options differ outside adaptive verification"

    a, b = manifest(control), manifest(candidate)
    changed = {name for name in a.keys() | b.keys() if a.get(name) != b.get(name)}
    if graph_enabled:
        graph_suffix = f":{GRAPH_MOUNT}:ro"
        graph_mount, = (arg for arg in after if arg.startswith("<ARM>/") and arg.endswith(graph_suffix))
        graph_relative = graph_mount[len("<ARM>/"):-len(graph_suffix)]
        assert (candidate / graph_relative).read_text() == render_graph((control / graph_relative).read_bytes())
        expected_changed.add(graph_relative)
    metadata_suffix = f":{METADATA_MOUNT}:ro"
    metadata_mounts = [arg for arg in after if arg.startswith("<ARM>/") and arg.endswith(metadata_suffix)]
    if metadata_mounts:
        mount, = metadata_mounts
        metadata_relative = mount[len("<ARM>/"):-len(metadata_suffix)]
        if metadata_relative in changed:
            assert (candidate / metadata_relative).read_text() == render_metadata((control / metadata_relative).read_bytes())
            expected_changed.add(metadata_relative)
    assert changed == expected_changed
    for stage, files in ((control, a), (candidate, b)):
        for name in changed & files.keys():
            assert sha256((stage / name).read_bytes()).hexdigest() == files[name]
    return {"only_adaptive_configuration_delta": True, "identical_manifest_entries": len(a.keys() - changed),
            "changed_manifest_entries": sorted(changed)}


def audit(job, metrics_tools):
    read = run_path(str(metrics_tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    receipts, stages, times_by_role = {}, {}, {}
    for role in ("control", "candidate"):
        stage = Path((job / f"{role}.path").read_text().strip()).resolve(strict=True)
        stage.relative_to(job)
        assert (stage / "formal.exit").read_text().strip() == "0"
        fixed_hash = sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest()
        assert fixed_hash == PROOF_SHA
        accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
        manifest_data = json.loads(accepted.read_bytes())
        for kind, count in (("warmup", 16), ("formal", 32)):
            row, = (p for p in manifest_data["phase_checks"] if p["phase"] == kind)
            assert (row["input_tokens"], row["output_tokens"], row["successful"], row["max_concurrency"]) == (65536, 1024, count, 16)
            assert row["exact_actual_inputs_match_shared_dataset"] and not row["steady_activity"]["observed_activity"]
        assert row["SQLite_timestamp_contract"]["SQLite_contained_by_CLI_wall"]
        load_times = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
        times, accepted_hash = read(accepted, load_times, 65536)
        assert len(times) == 32
        metrics = client_metrics(times)
        assert abs(metrics["wall_s"] - row["SQLite_timestamp_contract"]["duration_s"]) < 0.001
        log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
        assert b"TASK18_TP4_TIER_GATHER " not in log and b"TASK18_TP4_TIER_GRAPH " not in log
        if role == "candidate":
            assert b"DSpark ragged-verify scheduler enabled (mode=compact" in log and b"graph_tier=dp-gathered" in log
        receipts[role] = {"accepted_sha256": accepted_hash, "fixed_answer_sha256": fixed_hash, **metrics}
        times_by_role[role], stages[role] = times, stage
    left, right = times_by_role["control"], times_by_role["candidate"]
    assert left.keys() == right.keys()
    assert set(sorted(left, key=lambda key: left[key][0])[:16]) == set(sorted(right, key=lambda key: right[key][0])[:16])
    return {"scope": "Same-host, cold 64K C16, native then adaptive verification. Client metrics recomputed from retained SQLite.",
            "matched_requests": 32, "matched_initial_wave": 16, "scope_verification": verify_scope(**stages),
            **receipts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("metrics_tools", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.job.resolve(strict=True), args.metrics_tools), indent=2, allow_nan=False))
