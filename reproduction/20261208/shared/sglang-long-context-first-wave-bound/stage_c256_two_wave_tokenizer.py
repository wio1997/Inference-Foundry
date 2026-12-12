"""Add only native dynamic batch tokenization to the qualified 256K two-wave arm."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from stage_c256_prefill_two_waves import QUALITY, WRAPPER, stage
from stage_fuseep_batch_validation_formal import digest, read_manifest


TWO_WAVE_ACCEPTED = "823e267f10237a796f4c11a61754977bc5092a9344fee86e507764bf7f90b302"
TWO_WAVE_WRAPPER = "7cfe9e3be813429694e8f6fbb4c0ea5dd04735530cc8697e6e9e6b77c1f8b069"
FLAG = "--enable-dynamic-batch-tokenizer"


def normalized_args(arm):
    name = (arm / "name").read_text().strip()
    return [value.replace(str(arm), "<ARM>").replace(name, "<NAME>")
            for value in shlex.split((arm / "launch.sh").read_text())]


def prepare(reference, qualified, candidate):
    accepted, = (qualified / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) == TWO_WAVE_ACCEPTED
    assert (qualified / "formal.exit").read_text().strip() == "0"
    assert digest(qualified / "fixed-answer-262144.json") == QUALITY
    result = stage(reference, candidate, "two-wave")
    args = normalized_args(candidate)
    assert normalized_args(qualified) == args
    assert result["wrapper_sha256"] == TWO_WAVE_WRAPPER
    assert FLAG not in shlex.split(args[-1])

    launcher = candidate / "launch.sh"
    actual = shlex.split(launcher.read_text())
    arm_name = candidate / "name"
    previous_name = arm_name.read_text().strip()
    name = previous_name.replace("-two-wave-", "-two-wave-tokenizer-", 1)
    assert previous_name != name
    actual[actual.index("--name") + 1] = name
    actual[actual.index(f"task18.run={previous_name}")] = f"task18.run={name}"
    actual[-1] = f"{actual[-1]} {FLAG}"
    launcher.write_text(shlex.join(actual) + "\n")
    arm_name.write_text(name + "\n")
    assert normalized_args(candidate) == args[:-1] + [f"{args[-1]} {FLAG}"]

    review = candidate / "launch-review.json"
    metadata = json.loads(review.read_bytes())
    metadata["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (launcher, arm_name, review):
        entries[path.name] = digest(path)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(entries.items())))
    expected = read_manifest(qualified / "inputs.sha256")
    assert {name for name in entries.keys() | expected.keys() if entries.get(name) != expected.get(name)} == {
        "name", "launch.sh", "launch-review.json",
    }
    source, = (candidate / value[len("<ARM>/"):-len(f":{WRAPPER}:ro")]
               for value in args if value.endswith(f":{WRAPPER}:ro"))
    assert digest(source) == TWO_WAVE_WRAPPER
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**result, "reference_two_wave_accepted_sha256": digest(accepted),
            "only_serving_arg_added": FLAG, "launch_sha256": digest(launcher),
            "frozen_inputs_identical": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "qualified", "candidate"):
        parser.add_argument(key, type=Path)
    paths = [path.resolve(strict=True) for path in vars(parser.parse_args()).values()]
    print(json.dumps(prepare(*paths), indent=2))
