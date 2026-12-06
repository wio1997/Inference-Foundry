"""Combine the verified prefill-queue fix with the previous DP budget object."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from build_xllm_scheduler_overlay import ARCHIVE, OBJECT, digest
from run_prefill_dp_deferral_probe import MAIN_OBJECT, POLICY_OBJECT, link_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before = json.loads((args.previous / "engine-build.json").read_text())
    receipt = json.loads((args.probe / "probe-receipt.json").read_text())
    assert receipt["probe_exit"] == {"original": 1, "patched": 0}
    assert receipt["source_archive_unchanged"]
    assert receipt["patched_policy_sha256"] == digest(args.probe / "scheduler_policy.cpp")
    assert before["origin_relative_rpath_verified"]
    budget_object = args.previous / OBJECT.name
    assert before["scheduler_object_sha256"] == digest(budget_object)

    linked_archive = args.output / ARCHIVE.name
    shutil.copyfile(args.probe / ARCHIVE.name, linked_archive)
    subprocess.run(["ar", "rcs", linked_archive, budget_object], check=True)
    members = subprocess.check_output(["ar", "t", linked_archive], text=True).splitlines()
    assert members.count(OBJECT.name) == members.count(POLICY_OBJECT.name) == 1

    engine = args.output / "xllm"
    link_probe(args.build, args.target, engine, Path(MAIN_OBJECT), linked_archive)
    tags = subprocess.check_output(["readelf", "-d", engine], text=True).splitlines()
    rpaths = [line for line in tags if "RPATH" in line or "RUNPATH" in line]
    assert any("$ORIGIN" in line for line in rpaths)
    assert all(r"\$ORIGIN" not in line for line in rpaths)
    print(json.dumps({"previous_engine_sha256": before["engine_sha256"],
                      "engine_sha256": digest(engine),
                      "scheduler_archive_sha256": digest(linked_archive),
                      "budget_object_sha256": digest(budget_object),
                      "policy_object_sha256": digest(args.probe / POLICY_OBJECT.name),
                      "policy_source_sha256": receipt["patched_policy_sha256"],
                      "origin_relative_rpath_verified": True}))


if __name__ == "__main__":
    main()
