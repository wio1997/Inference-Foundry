"""Check the launch, wrapper and frozen input scope of a cold-64K pair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex


POLICY_ARGS = ("-e", "SGLANG_TASK18_SAME_DP_REPLICA_POLICY=/task/same-dp-replica-policy.json")
HELPER_ARGS = ("-v", "<ARM>/swa-tail-overlay/fuseep_same_dp_replicas.py:"
               "/sgl-workspace/sglang/python/fuseep_same_dp_replicas.py:ro")
EXPECTED_FILES = {
    "launch.sh", "launch-review.json", "name", "runtime/same-dp-replica-policy.json",
    "swa-tail-overlay/fuseep_dsv41.py", "swa-tail-overlay/fuseep_same_dp_replicas.py",
}


def normalized_launch(arm):
    args = [x.replace(f"{arm}/", "<ARM>/") for x in shlex.split((arm / "launch.sh").read_text())]
    args[args.index("--name") + 1] = "<NAME>"
    return ["task18.run=<NAME>" if x.startswith("task18.run=") else x for x in args]


def manifest(arm):
    entries = {}
    for line in (arm / "inputs.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        if name in entries:
            raise ValueError(f"Repeated manifest entry {name}")
        entries[name] = digest
    return entries


def verify(job):
    control, candidate = [Path((job / f"{role}.path").read_text().strip()).resolve(strict=True)
                          for role in ("control", "candidate")]
    for arm in (control, candidate):
        arm.relative_to(job)
    a, b = [normalized_launch(arm) for arm in (control, candidate)]
    for flag, value in (HELPER_ARGS, POLICY_ARGS):
        if b.count(value) != 1 or value in a:
            raise ValueError("Expected a single candidate policy declaration")
        pos = b.index(value)
        if pos < 1 or b[pos - 1] != flag:
            raise ValueError("Replica declaration has an unexpected Docker flag")
        del b[pos - 1:pos + 1]
    if a != b:
        raise ValueError("Other Docker arguments changed between the two arms")
    before, after = [manifest(arm) for arm in (control, candidate)]
    delta = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    if delta != EXPECTED_FILES:
        raise ValueError(f"Unexpected frozen input or overlay changes: {sorted(delta ^ EXPECTED_FILES)}")
    for root, entries in ((control, before), (candidate, after)):
        for name in sorted(delta & entries.keys()):
            path = (root / name).resolve(strict=True)
            path.relative_to(root)
            if sha256(path.read_bytes()).hexdigest() != entries[name]:
                raise ValueError(f"Changed file does not match its manifest: {name}")
    return {"scope": "Normalized Docker argv and declared staged input manifests. Host paths and labels are elided.",
            "normalized_launch_matches_after_policy_arguments_removed": True,
            "common_manifest_entries": len((before.keys() & after.keys()) - delta),
            "changed_or_added": sorted(delta), "control_wrapper_sha256": before["swa-tail-overlay/fuseep_dsv41.py"],
            "candidate_wrapper_sha256": after["swa-tail-overlay/fuseep_dsv41.py"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(verify(parser.parse_args().job.resolve(strict=True)), indent=2))
