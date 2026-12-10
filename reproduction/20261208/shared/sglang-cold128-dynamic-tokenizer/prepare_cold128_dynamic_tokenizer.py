"""Enable the native batched tokenizer on an isolated copy of the accepted arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

import stage_fuseep_batch_validation_formal as artifacts


CONTROLS = {
    131072: ("66611dfd1dc324c568cf9e4d42a9f4e3f35966136162d9e36a296a52460a819a",
             "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a"),
    262144: ("633400f9520fc6fefb725f6e96acaad1eaa057bd7d1b429ee07459a473655b85",
             "60233db9d2726a53717d5a802aadd25d2596a8a5e45557cfc4cb94838a0eaf96"),
}
FLAG = "--enable-dynamic-batch-tokenizer"
ROTATED_INPUTS = "eece2930cec5ea94532babd5e71c9e8f3597c2b2feb0543e8f1ccb26c7cd2781"
ROTATED_OVERLAYS = {
    "runtime/compat/runtime/g31/engram_gate_a3.py":
        "546e9dac51436d31d47bdd459bc4cdd0c41dbc8e7c453e27fa3da57dcc684de5",
    "runtime/compat/runtime/g33/engram_npu_uva.py":
        "6e1dd3b02ad3a340c2b1203e86ef7193c33816517076498d708616470fd94387",
}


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
    relocations = artifacts.RELATIVE_STAGE_FILES
    if input_tokens == 262144:
        assert digest(control / "inputs.sha256") == ROTATED_INPUTS
        assert all(digest(control / path) == expected for path, expected in ROTATED_OVERLAYS.items())
        # The accepted 256K arm intentionally replaces these two Engram assets.
        artifacts.RELATIVE_STAGE_FILES = relocations | ROTATED_OVERLAYS.keys()
    try:
        files, seeds = artifacts.immutable_inputs(control, candidate, original, output)
    finally:
        artifacts.RELATIVE_STAGE_FILES = relocations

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
    reuse = candidate.parent / "validated-allocator-source.path"
    reused = None
    if reuse.is_file():
        from seed_qualified_allocator_and_owner_cache import seed

        donor = Path(reuse.read_text().strip()).resolve(strict=True)
        proof = seed(candidate, donor, control)
        receipt = candidate / "qualified-kernel-cache-reuse.json"
        receipt.write_text(json.dumps(proof, indent=2) + "\n")
        reused = {"groups": len(proof["cache_groups"]), "receipt_sha256": digest(receipt)}
    return {
        "scope": "One native serving flag, same image, datasets, worker layout and exact model.",
        "input_tokens": input_tokens,
        "reference_launch_sha256": control_hash, "candidate_launch_sha256": digest(launcher),
        "only_serving_arg_added": FLAG, "frozen_input_files": files, "compile_seed_files": seeds,
        "allocator_and_owner_cache_reuse": reused,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--input-tokens", type=int, choices=tuple(CONTROLS), default=131072)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.candidate.resolve(strict=True), args.input_tokens),
                     indent=2))
