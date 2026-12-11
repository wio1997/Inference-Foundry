"""Bind a qualified SPS table and the TP4 tier candidate to the pinned control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_tp4_adaptive_tier import OPTION, render


PLANNER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/speculative/dspark_components/dspark_planner.py"
TABLE_MOUNT = "/task/sps-calibration/dspark-sps.json"
TABLE_ARG = "--speculative-dspark-sps-table-path"


def qualified_table(calibration):
    if (calibration / "calibration.exit").read_text().strip() != "0":
        raise ValueError("SPS calibration did not qualify")
    audit_path = calibration / "sps-calibration-audit.json"
    audit = json.loads(audit_path.read_bytes())
    if not audit["full_steady_step_coverage"] or audit["profile_context_tokens"] != 65536:
        raise ValueError("SPS table does not cover the requested 64K graph sizes")
    stage = Path((calibration / "candidate.path").read_text().strip()).resolve(strict=True)
    stage.relative_to(calibration.resolve(strict=True))
    table = stage / "runtime/sps-calibration/dspark-sps.json"
    table_sha = sha256(table.read_bytes()).hexdigest()
    if audit["source_sha256"][table.name] != table_sha:
        raise ValueError("SPS table no longer matches the verified calibration")
    return table, table_sha, sha256(audit_path.read_bytes()).hexdigest()


def launch_arguments(args, planner):
    entry = args.index("--entrypoint")
    options = ("SGLANG_RAGGED_VERIFY_MODE", OPTION)
    existing = {arg.split("=", 1)[0] for arg in args[:entry] if "=" in arg}
    if existing.intersection(options) or TABLE_ARG in args[-1]:
        raise ValueError("The base launch already configures adaptive verification")
    if any(arg.endswith(f":{PLANNER_MOUNT}:ro") for arg in args):
        raise ValueError("The base launch already replaces the DSpark planner")
    patched = args[:entry] + ["-e", f"{options[0]}=compact", "-e", f"{options[1]}=1",
                              "-v", f"{planner.resolve()}:{PLANNER_MOUNT}:ro"] + args[entry:]
    patched[-1] += f" {TABLE_ARG} {TABLE_MOUNT}"
    return patched


def stage(control, candidate, planner_source, calibration):
    from stage_early_prefill import ACCEPTED, INPUTS, LAUNCH
    from stage_fuseep_batch_validation_formal import read_manifest
    from stage_graph_query_readback import stage as clone_control

    table, table_sha, audit_sha = qualified_table(calibration)
    planner_code = render(planner_source.read_bytes())
    proof = clone_control(control, candidate, ACCEPTED, LAUNCH, INPUTS,
                          build_backend=None, run_label="tp4-adaptive-verify")
    planner = candidate / "overlay/task18_tp4_dspark_planner.py"
    planner.write_text(planner_code)
    table_copy = candidate / "runtime/sps-calibration/dspark-sps.json"
    table_copy.parent.mkdir()
    copyfile(table, table_copy)
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    launch.write_text(shlex.join(launch_arguments(args, planner)) + "\n")

    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = sha256(launch.read_bytes()).hexdigest()
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for file in (planner, table_copy, launch, review):
        entries[file.relative_to(candidate).as_posix()] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{value}  {name}\n" for name, value in sorted(entries.items())))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "candidate_launch_sha256": details["formal_launch_sha256"], "serving_arguments_unchanged": False,
            "planner_sha256": sha256(planner_code.encode()).hexdigest(), "sps_table_sha256": table_sha,
            "sps_audit_sha256": audit_sha, "mode": "compact", "simulated_acceptance": False,
            "launch_changes": ["compact mode", "TP4 tier agreement", "pinned SPS table"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "planner_source", "calibration"):
        parser.add_argument(name, type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
