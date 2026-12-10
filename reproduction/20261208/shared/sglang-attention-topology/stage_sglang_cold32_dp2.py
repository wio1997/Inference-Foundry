"""Change only the attention DP geometry of the qualified cold32K launch."""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess

import stage_fuseep_batch_validation_formal as common


DP4 = re.compile(r"(?<!\S)--dp-size[ \t]+4(?!\S)")


def render(argv):
    candidate = list(argv)
    locations = [index for index, text in enumerate(candidate) if DP4.search(text)]
    if len(locations) != 1:
        raise ValueError("The qualified launcher must declare one attention DP size")
    index = locations[0]
    command = candidate[index]
    required = (r"--tp-size[ \t]+16\b", r"--enable-dp-attention\b",
                r"--max-running-requests[ \t]+16\b", r"--chunked-prefill-size[ \t]+32768\b")
    if any(len(re.findall(pattern, command)) != 1 for pattern in required):
        raise ValueError("Unexpected qualified topology or client-capacity parameters")
    candidate[index], count = DP4.subn("--dp-size 2", command)
    if count != 1:
        raise ValueError("The launcher contains extra attention DP settings")
    return candidate


def stage(control, output):
    common.bind = lambda wrapper, model: (wrapper, model)
    common.stage(control, output)
    launcher = output / "launch.sh"
    before = shlex.split(launcher.read_text())
    launcher.write_text(shlex.join(render(before)) + "\n")
    config = output / "launch-review.json"
    review = json.loads(config.read_bytes())
    review["formal_launch_sha256"] = common.digest(launcher)
    config.write_text(json.dumps(review, indent=2) + "\n")
    manifest = output / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for path in (launcher, config):
        entries[path.name] = common.digest(path)
    manifest.write_text("".join(f"{entries[p]}  {p}\n" for p in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"], cwd=output, check=True)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    proof = json.loads((output / "batch-validation-launch.json").read_bytes())
    proof["candidate_launch_sha256"] = common.digest(launcher)
    proof["same_serving_args"] = False
    proof["intended_change"] = {"attention_dp": [4, 2], "attention_tp": [4, 8]}
    if any(r["base"] != r["candidate"] for r in proof["changed_mounted_sources"]):
        raise ValueError("The topology trial changed model code")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.output.resolve(strict=True)), indent=2))
