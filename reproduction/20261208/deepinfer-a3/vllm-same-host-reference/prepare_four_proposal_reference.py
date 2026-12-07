"""Prepare the identical vLLM reference command with an explicit four-proposal budget."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import re
import shlex


def write(path, data):
    with path.open("x") as stream:
        stream.write(data)


def prepare(baseline_launch, recipe, stage):
    original = shlex.split(baseline_launch.read_text())
    command = original[-1]
    opts = re.compile(r'("num_speculative_tokens"\s*:\s*)5\b')
    patch, count = opts.subn(r"\g<1>4", command)
    if count != 1:
        raise ValueError("Expected one five-proposal budget in the actual native launcher")
    restored, matches = re.subn(r'("num_speculative_tokens"\s*:\s*)4\b', r"\g<1>5", patch)
    if matches != 1 or restored != command:
        raise ValueError("The proposal budget change did not round-trip")
    candidate = list(original)
    name_index = candidate.index("--name") + 1
    candidate[name_index] = "task18-vllm-four-proposals-" + stage.name.rsplit(".", 1)[-1]
    candidate[-1] = patch
    write(stage / "launch-four-proposals.sh", shlex.join(candidate) + "\n")

    check = (recipe / "check_ready.py").read_text()
    native = '"speculative_config": {"method": "dspark", "num_speculative_tokens": 5, "enforce_eager": False}'
    if check.count(native) != 1:
        raise ValueError("Expected the pinned native depth in the readiness check")
    check = check.replace(native, native.replace('tokens": 5', 'tokens": 4'))
    compile(check, "check_ready.py", "exec")
    write(stage / "check_ready.py", check)
    deployment = stage / "deployment"
    deployment.mkdir()
    for name in ("vllm-extra-expected.json", "vllm-docker.json"):
        source = recipe / "deployment" / name
        body = source.read_text()
        # The launch description can also embed the exact CLI JSON as a string.
        adjusted = re.sub(r'(num_speculative_tokens(?:\\)?["]\s*:\s*)5\b', r"\g<1>4", body)
        json.loads(adjusted)
        write(deployment / name, adjusted)
    evidence = {
        "baseline_launch_sha256": sha256(baseline_launch.read_bytes()).hexdigest(),
        "candidate_launch_sha256": sha256((stage / "launch-four-proposals.sh").read_bytes()).hexdigest(),
        "source_num_speculative_tokens": 5,
        "candidate_num_speculative_tokens": 4,
        "candidate_container_name": candidate[name_index],
        "unchanged_fields_round_trip": True,
        "check_ready_depth_updated": True,
        "runtime_launched": False,
    }
    write(stage / "preflight.json", json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("baseline_launch", "recipe", "stage"):
        parser.add_argument(arg, type=Path)
    cfg = parser.parse_args()
    prepare(cfg.baseline_launch, cfg.recipe, cfg.stage)
