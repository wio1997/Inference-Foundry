"""Extend an unstarted cold32K host-trace candidate with bounded NPU profiling."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
from shutil import copyfile

COLLECTOR_BEFORE = "15bbde40afa143e6e63f1dd4f96cd46bbb12e805c14dcc970275307fe331352b"
COLLECTOR_AFTER = "4d96ee5b8036660beeb6c046a1a9514e6bc6219ebd8fd0e19f5fd7a365e87221"
SERVER_IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
COLLECTOR = "trace-overlay/sglang_scheduler_trace.py"
HELPER = "trace-overlay/profile_following_prefill.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rewrite_manifest(stage):
    index = stage / "inputs.sha256"
    updated = {COLLECTOR, "launch.sh", "launch-review.json"}
    entries = [line.split(maxsplit=1) for line in index.read_text().splitlines()]
    if not updated.issubset({name for _, name in entries}) or any(name == HELPER for _, name in entries):
        raise ValueError("The staged inputs do not match the unprofiled trace layout")
    entries.append((digest(stage / HELPER), HELPER))
    index.write_text("".join(f"{digest(stage / name) if name in updated else value}  {name}\n"
                             for value, name in entries))


def prepare(stage, patch, profile):
    with (stage / "formal.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (stage / "formal.phase").exists() or digest(stage / COLLECTOR) != COLLECTOR_BEFORE:
            raise ValueError("The candidate is already running or its collector changed")
        args = shlex.split((stage / "launch.sh").read_text())
        image = args.index(SERVER_IMAGE)
        if any("SGLANG_TASK18_PROFILE_FOLLOWING" in arg or "profile_following_prefill.py:" in arg for arg in args):
            raise ValueError("The staged launcher already enables following Prefill profiling")
        subprocess.run(["patch", "--batch", "--no-backup-if-mismatch", "-F0", "-p1", "-i", str(patch)],
                       check=True, cwd=stage / "trace-overlay", capture_output=True)
        if digest(stage / COLLECTOR) != COLLECTOR_AFTER:
            raise ValueError("The new collector digest differs from the reviewed patch")
        copyfile(profile, stage / HELPER)
        for filename in (COLLECTOR, HELPER):
            compile((stage / filename).read_bytes(), filename, "exec")

        args[image:image] = [
            "-v", f"{stage / HELPER}:/sgl-workspace/sglang/python/profile_following_prefill.py:ro",
            "-e", "SGLANG_TASK18_PROFILE_FOLLOWING=1",
        ]
        launcher = stage / "launch.sh"
        launcher.write_text(shlex.join(args) + "\n")
        launch_review = stage / "launch-review.json"
        review = json.loads(launch_review.read_bytes())
        review["formal_launch_sha256"] = digest(launcher)
        launch_review.write_text(json.dumps(review, indent=2) + "\n")
        rewrite_manifest(stage)
        subprocess.run(["bash", "-n", str(launcher)], check=True)
        subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"],
                       check=True, cwd=stage)
    return {"observer": COLLECTOR_AFTER, "profiler": digest(stage / HELPER), "launcher": digest(launcher),
            "inputs": digest(stage / "inputs.sha256"), "score_scope": "device diagnostic only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "patch", "profile"):
        parser.add_argument(name, type=Path)
    args = [path.resolve(strict=True) for path in vars(parser.parse_args()).values()]
    print(json.dumps(prepare(*args), indent=2))
