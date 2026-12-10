"""Stage the idle sender candidate with the selected cold-64K launch flags."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_cold64_tail_tokenizer import FLAG, stage
from prepare_idle_swa_tail_buffers import MOUNTED


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(control, candidate, rendered, proof_path, cpu_path):
    proof = json.loads(proof_path.read_bytes())
    assert proof["output_sha256"] == {name: digest(rendered / name) for name in MOUNTED}
    cpu = json.loads(cpu_path.read_bytes())
    assert cpu["same_buffers_across_calls_and_layers"] and len(cpu["cases"]) == 7
    assert all(case["new_torch_ops"] <= case["old_torch_ops"] for case in cpu["cases"])
    binding = stage(control, candidate, 65536)
    overlay = candidate / "swa-idle-input-overlay"
    overlay.mkdir()
    for name in MOUNTED:
        copyfile(rendered / name, overlay / name)
    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    original = shlex.split((control / "launch.sh").read_text())
    assert args[-1] == f"{original[-1]} {FLAG}"
    args[-1] = original[-1]
    seen = set()
    for index, arg in enumerate(args[1:], 1):
        if args[index - 1] != "-v":
            continue
        local, dest, *flags = arg.split(":")
        name = Path(dest).name
        if name in MOUNTED:
            assert flags == ["ro"] and Path(local).is_relative_to(candidate)
            assert name not in seen and digest(Path(local)) == MOUNTED[name]
            args[index] = ":".join((str(overlay / name), dest, *flags))
            seen.add(name)
    assert seen == set(MOUNTED)

    tag = "task18-sglang-cold64-idle-tail-" + candidate.name.rsplit(".", 1)[-1]
    name = candidate / "name"
    name.write_text(tag + "\n")
    args[args.index("--name") + 1] = tag
    label, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[label] = "task18.run=" + tag
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for path in (launcher, name, review, *overlay.iterdir()):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name],
                   cwd=candidate, check=True)
    return {
        "scope": "Only the eager 32-row replay tail uses reusable inputs on zero local rows.",
        "control_launch_sha256": binding["reference_launch_sha256"],
        "launch_sha256": digest(launcher), "inputs_sha256": digest(manifest),
        "unchanged_serving_arguments": True, "cpu_fixture_sha256": digest(cpu_path),
        "frozen_inputs": binding["frozen_input_files"], "compile_seed_files": binding["compile_seed_files"],
        "shared_storage_bytes": cpu["shared_storage_bytes"], "overlays": proof["output_sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "rendered", "proof_path", "cpu_path"):
        parser.add_argument(name, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
