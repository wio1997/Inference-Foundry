"""Stage the accepted DP4 cold-32K configuration with mixed chunking enabled."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from stage_fuseep_batch_validation_formal import immutable_inputs


CONTROL = "48439cbaf2b2d3cca77d53a824f0368ec7a767473d1095172142c549c62b44d6"
QUALITY = "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"
OPTION = " --enable-mixed-chunk"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(control, treatment):
    assert (control / "formal.exit").read_text().strip() == "0"
    assert digest(control / "launch.sh") == CONTROL
    assert digest(control / "fixed-answer-32768.json") == QUALITY
    assert not any(treatment.iterdir())
    original = shlex.split((control / "launch.sh").read_text())
    assert original[:2] == ["docker", "run"]
    engine = original[-1]
    for option in ("--dp-size 4", "--tp-size 16", "--chunked-prefill-size 32768",
                   "--prefill-decode-interval 1", "--speculative-num-draft-tokens 5"):
        assert option in engine
    assert OPTION.strip() not in engine
    prefix = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    source, = (Path(arg[len(prefix):]).relative_to("/task") for arg in original if arg.startswith(prefix))
    plan = json.loads((control / "runtime" / source).read_text())
    output = Path(plan["output_dir"]).relative_to("/task")
    files, cache = immutable_inputs(control, treatment, original, output)

    args = list(original)
    name = f"task18-sglang-mixed-cold32-{treatment.name.rsplit('.', 1)[-1]}"
    name_at = args.index("--name") + 1
    label_at, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[name_at], args[label_at] = name, f"task18.run={name}"
    for i, arg in enumerate(args):
        if i and args[i - 1] == "-v":
            local, inside, *flags = arg.split(":")
            origin = Path(local)
            if origin.is_relative_to(control):
                candidate = treatment / origin.relative_to(control)
                if origin.is_dir():
                    candidate.mkdir(parents=True, exist_ok=True)
                candidate.resolve(strict=True).relative_to(treatment)
                args[i] = ":".join([str(candidate), inside, *flags])
    args[-1] = engine + OPTION
    assert all(before == after or i in (name_at, label_at, len(args) - 1)
               or (args[i - 1] == "-v" and before.replace(f"{control}/", f"{treatment}/", 1) == after)
               for i, (before, after) in enumerate(zip(original, args)))
    launcher = treatment / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    (treatment / "name").write_text(name + "\n")
    review_path = treatment / "launch-review.json"
    review = json.loads(review_path.read_text())
    review["formal_launch_sha256"] = digest(launcher)
    review_path.write_text(json.dumps(review, indent=2) + "\n")
    manifest = treatment / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for name in ("name", "launch.sh", "launch-review.json"):
        entries[name] = digest(treatment / name)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    (treatment / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=treatment, check=True)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    return {"reference_launch_sha256": CONTROL, "candidate_launch_sha256": digest(launcher),
            "only_serving_arg_added": OPTION.strip(), "frozen_input_files": files,
            "compile_seed_files": cache}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "treatment"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.treatment.resolve(strict=True)), indent=2))
