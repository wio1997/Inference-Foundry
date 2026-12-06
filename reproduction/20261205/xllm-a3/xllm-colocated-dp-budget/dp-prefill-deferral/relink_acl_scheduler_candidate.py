"""Relink the verified scheduler policy into the working four-proposal ACL build."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from build_xllm_scheduler_overlay import ARCHIVE, OBJECT, digest
from run_prefill_dp_deferral_probe import (
    MAIN_OBJECT,
    POLICY_OBJECT,
    compile_object,
    link_probe,
)

ACL_TRIAL = "DeepSeek-V4.1 DSpark requires one explicit trial mode."
ZERO_PROPOSALS = "DeepSeek-V4.1 does not support speculative decoding: grouped KV"


def contains(path, literal):
    result = subprocess.run(["grep", "-aFq", "--", literal, path], check=False)
    assert result.returncode in (0, 1), result.returncode
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("original_policy", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("baseline_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    previous_engine = args.previous / "xllm"
    previous_archive = args.previous / ARCHIVE.name
    previous = json.loads((args.previous / "engine-build.json").read_text())
    probe = json.loads((args.probe / "probe-receipt.json").read_text())
    assert digest(previous_engine) == previous["engine_sha256"]
    assert digest(previous_archive) == previous["scheduler_archive_sha256"]
    assert digest(args.target) == args.baseline_sha256
    for engine in (args.target, previous_engine):
        assert contains(engine, ACL_TRIAL) and not contains(engine, ZERO_PROPOSALS)

    patched_policy = args.probe / "scheduler_policy.cpp"
    assert digest(args.original_policy) == probe["original_policy_sha256"]
    assert digest(patched_policy) == probe["patched_policy_sha256"]
    assert probe["probe_exit"] == {"original": 1, "patched": 0}
    policy = args.output / POLICY_OBJECT.name
    compile_object(args.build, args.original_policy, patched_policy, policy)

    archive = args.output / ARCHIVE.name
    shutil.copyfile(previous_archive, archive)
    subprocess.run(["ar", "rcs", archive, policy], check=True)
    members = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
    assert members == subprocess.check_output(["ar", "t", previous_archive], text=True).splitlines()
    assert members.count(POLICY_OBJECT.name) == 1
    budget = subprocess.check_output(["ar", "p", archive, OBJECT.name])
    assert hashlib.sha256(budget).hexdigest() == previous["scheduler_object_sha256"]

    engine = args.output / "xllm"
    link_probe(args.build, args.target, engine, Path(MAIN_OBJECT), archive)
    assert contains(engine, ACL_TRIAL) and not contains(engine, ZERO_PROPOSALS)
    dynamic = subprocess.check_output(["readelf", "-d", engine], text=True)
    assert "$ORIGIN" in dynamic and r"\$ORIGIN" not in dynamic
    receipt = {
        "working_acl_baseline_sha256": args.baseline_sha256,
        "previous_engine_sha256": previous["engine_sha256"],
        "engine_sha256": digest(engine),
        "scheduler_archive_sha256": digest(archive),
        "budget_object_sha256": previous["scheduler_object_sha256"],
        "policy_object_sha256": digest(policy),
        "policy_source_sha256": digest(patched_policy),
        "common_archive_sha256": digest(args.build / "xllm/core/common/libcommon.a"),
        "runtime_archive_sha256": digest(args.build / "xllm/core/runtime/libruntime.a"),
        "speculative_archive_sha256": digest(
            args.build / "xllm/core/framework/speculative/libspeculative.a"
        ),
        "explicit_acl_trial_marker_verified": True,
        "origin_relative_rpath_verified": True,
    }
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
