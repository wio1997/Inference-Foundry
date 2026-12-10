"""Bind the scoped receive capacity to the frozen cold-64K service."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_cold64_tail_tokenizer import FLAG, stage
from prepare_cold64_single_dp_prefill_bound import MODEL_SHA, WRAPPER_SHA, SWITCH
from stage_fuseep_batch_validation_formal import digest, read_manifest


SOURCES = {"deepseek_v4.py": MODEL_SHA, "fuseep_dsv41.py": WRAPPER_SHA}


def prepare(control, candidate, rendered, proof_path):
    proof = json.loads(proof_path.read_bytes())
    assert proof["capacity"] == 49152
    assert proof["output_sha256"] == {name: digest(rendered / name) for name in SOURCES}
    binding = stage(control, candidate, 65536)
    overlay = candidate / "one-dp-prefill-overlay"
    overlay.mkdir()
    for name in SOURCES:
        copyfile(rendered / name, overlay / name)
    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    old = shlex.split((control / "launch.sh").read_text())
    assert args[-1] == f"{old[-1]} {FLAG}"
    args[-1] = old[-1]
    assert not any(v.startswith(SWITCH + "=") for v in args)
    seen = set()
    for i, token in enumerate(args[1:], 1):
        if args[i - 1] != "-v":
            continue
        host, dest, *mode = token.split(":")
        name = Path(dest).name
        if name in SOURCES:
            assert name not in seen and mode == ["ro"] and digest(Path(host)) == SOURCES[name]
            args[i] = ":".join((str(overlay / name), dest, *mode))
            seen.add(name)
    assert seen == set(SOURCES)
    image, = (i for i, token in enumerate(args) if token.startswith("sha256:") and len(token) == 71)
    args[image:image] = ["-e", SWITCH + "=1"]
    name = "task18-sglang-cold64-one-dp-bound-" + candidate.name.rsplit(".", 1)[-1]
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    args[args.index("--name") + 1] = name
    label, = (i for i, v in enumerate(args) if v.startswith("task18.run="))
    args[label] = "task18.run=" + name
    launcher.write_text(shlex.join(args) + "\n")

    review = candidate / "launch-review.json"
    data = json.loads(review.read_bytes())
    data["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(data, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for p in (launcher, review, name_file, *overlay.iterdir()):
        entries[p.relative_to(candidate).as_posix()] = digest(p)
    manifest.write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name],
                   cwd=candidate, check=True)
    return {
        "scope": "Only the proven one-DP sharded Prefill shape uses precomputed receive capacity.",
        "reference_launch_sha256": binding["reference_launch_sha256"],
        "launch_sha256": digest(launcher), "inputs_sha256": digest(manifest),
        "unchanged_serving_arguments": True, "overlays": proof["output_sha256"],
        "frozen_inputs": binding["frozen_input_files"], "compile_seed_files": binding["compile_seed_files"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "rendered", "proof_path"):
        parser.add_argument(name, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
