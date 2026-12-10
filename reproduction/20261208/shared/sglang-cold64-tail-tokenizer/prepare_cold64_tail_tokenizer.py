"""Enable the native batched tokenizer on an isolated copy of the accepted arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

import stage_fuseep_batch_validation_formal as artifacts


CONTROLS = {
    65536: ("dccdeb98a3ba34f16841b54c9f07bd4b04bbc22f483c1a7675c1a2cb43f5203d",
            "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"),
}
INPUTS_SHA = "e2125492b44f8a2d551ad1bfa5b90e3a4991ee043b2156a8553078f07bfd3e0f"
FLAG = "--enable-dynamic-batch-tokenizer"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(control, candidate, input_tokens):
    control_hash, quality_hash = CONTROLS[input_tokens]
    assert not any(candidate.iterdir())
    assert (control / "formal.exit").read_text().strip() == "0"
    assert digest(control / "launch.sh") == control_hash
    assert digest(control / f"fixed-answer-{input_tokens}.json") == quality_hash
    original = shlex.split((control / "launch.sh").read_text())
    engine = original[-1]
    assert FLAG not in shlex.split(engine) and "--skip-tokenizer-init" not in shlex.split(engine)
    prefix = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    path, = (Path(arg[len(prefix):]).relative_to("/task") for arg in original if arg.startswith(prefix))
    plan = json.loads((control / "runtime" / path).read_text())
    output = Path(plan["output_dir"]).relative_to("/task")
    assert digest(control / "inputs.sha256") == INPUTS_SHA
    assert "SGLANG_TASK18_SWATAIL_NATIVE_MOE=1" in original
    files, seeds = artifacts.immutable_inputs(control, candidate, original, output)

    args = list(original)
    name = f"task18-sglang-cold{input_tokens // 1024}-tokenizer-" + candidate.name.rsplit(".", 1)[-1]
    name_at = args.index("--name") + 1
    label_at, = (i for i, item in enumerate(args) if item.startswith("task18.run="))
    args[name_at], args[label_at] = name, f"task18.run={name}"
    for i in range(1, len(args)):
        if args[i - 1] != "-v":
            continue
        host, dest, *mode = args[i].split(":")
        source = Path(host)
        if source.is_relative_to(control):
            mapped = candidate / source.relative_to(control)
            if source.is_dir():
                mapped.mkdir(parents=True, exist_ok=True)
            mapped.resolve(strict=True).relative_to(candidate)
            args[i] = ":".join([str(mapped), dest, *mode])
    args[-1] = f"{engine} {FLAG}"
    assert shlex.split(args[-1]) == shlex.split(engine) + [FLAG]
    assert len(original) == len(args)
    assert all(a == b or i in (name_at, label_at, len(args) - 1)
               or (args[i - 1] == "-v" and a.replace(f"{control}/", f"{candidate}/", 1) == b)
               for i, (a, b) in enumerate(zip(original, args)))
    (candidate / "name").write_text(name + "\n")
    launcher = candidate / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    review_file = candidate / "launch-review.json"
    review = json.loads(review_file.read_bytes())
    review["formal_launch_sha256"] = digest(launcher)
    review_file.write_text(json.dumps(review, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for name in ("name", launcher.name, review_file.name):
        entries[name] = digest(candidate / name)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--quiet", "--strict", manifest.name], cwd=candidate, check=True)
    return {
        "scope": "One native serving flag, same image, datasets, worker layout and exact model.",
        "input_tokens": input_tokens,
        "reference_launch_sha256": control_hash, "candidate_launch_sha256": digest(launcher),
        "only_serving_arg_added": FLAG, "frozen_input_files": files, "compile_seed_files": seeds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--input-tokens", type=int, choices=tuple(CONTROLS), default=65536)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.candidate.resolve(strict=True), args.input_tokens),
                     indent=2))
