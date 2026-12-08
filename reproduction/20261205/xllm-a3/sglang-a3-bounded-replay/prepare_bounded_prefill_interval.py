"""Change one scheduling argument in an isolated, measured SGLang replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex


SETTING = "--prefill-decode-interval"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(stage, control, candidate=0):
    launch = stage / "launch.sh"
    control_launch = control / "launch.sh"
    review = stage / "launch-review.json"
    report = json.loads(review.read_bytes())
    prior = json.loads((control / "launch-review.json").read_bytes())
    if report["formal_launch_sha256"] != digest(launch) or prior["formal_launch_sha256"] != digest(control_launch):
        raise ValueError("Scoring launch differs from the reviewed input")
    for name in ("baseline_launch_sha256", "input_manifest_sha256", "measured_source_manifest_sha256", "bounded_readiness_gate"):
        if report[name] != prior[name]:
            raise ValueError(f"The candidate changed the measured launch input: {name}")
    command = shlex.split(launch.read_text())
    before = shlex.split(command[-1])
    measured = shlex.split(shlex.split(control_launch.read_text())[-1])
    index = before.index(SETTING)
    if before.count(SETTING) != 1 or before[index + 1] != "1" or before != measured:
        raise ValueError("Expected the identical measured serving flags with interval 1")
    if "--enable-decoder-swa-bounded-replay" not in before:
        raise ValueError("Expected the bounded replay serving configuration")
    old_digest = digest(launch)
    # Preserve the container shell command quoting and all compound operations.
    anchor = f"{SETTING} 1"
    if command[-1].count(anchor) != 1:
        raise ValueError("Expected one interval setting in the container command")
    command[-1] = command[-1].replace(anchor, f"{SETTING} {candidate}", 1)
    after = shlex.split(command[-1])
    before[index + 1] = str(candidate)
    if before != after:
        raise ValueError("Unexpected difference beyond the interval value")
    launch.write_text(shlex.join(command) + "\n")
    report["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "option": SETTING, "control": 1, "candidate": candidate,
        "control_measured_launch_sha256": digest(control_launch),
        "candidate_before_sha256": old_digest, "candidate_launch_sha256": digest(launch),
    }, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("control", type=Path)
    cli.add_argument("--candidate", choices=(0, 2), type=int, default=0)
    args = cli.parse_args()
    prepare(args.stage.resolve(strict=True), args.control.resolve(strict=True), args.candidate)
