"""Rebind the exact cold-64K comparison pair to a verified standby checkpoint."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess


MODEL_INDEX = "c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rebind(stage, model, expected):
    launcher = stage / "launch.sh"
    assert digest(launcher) == expected["candidate_launch_sha256"]
    launch = shlex.split(launcher.read_text())
    engine = launch[-1]
    mounts = [(i, word.split(":")) for i, word in enumerate(launch) if i and launch[i - 1] == "-v"]
    old_task, = (Path(fields[0]).parent for _, fields in mounts if fields[1] == "/task")
    changed, model_count = [], 0
    for i, fields in mounts:
        original = Path(fields[0])
        if original.is_relative_to(old_task):
            replacement = stage / original.relative_to(old_task)
            replacement.resolve(strict=True).relative_to(stage)
            changed.append(fields[1])
        elif fields[1] == "/model":
            replacement = model
            model_count += 1
        else:
            continue
        launch[i] = ":".join([str(replacement), *fields[1:]])
    assert model_count == 1 and launch[-1] == engine and all(str(old_task) not in arg for arg in launch)
    name = f"task18-peer-local-query-{stage.name}-{stage.parent.name.rsplit('.', 1)[-1]}"
    launch[launch.index("--name") + 1] = name
    label, = (i for i, arg in enumerate(launch) if arg.startswith("task18.run="))
    launch[label] = "task18.run=" + name
    launcher.write_text(shlex.join(launch) + "\n")
    (stage / "name").write_text(name + "\n")
    (stage / "model.path").write_text(str(model) + "\n")
    launch_review = stage / "launch-review.json"
    review = json.loads(launch_review.read_bytes())
    review["formal_launch_sha256"] = digest(launcher)
    launch_review.write_text(json.dumps(review, indent=2) + "\n")
    formal = stage / "run_sglang_a3_tail_formal.sh"
    text = formal.read_text()
    old = "TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node"
    new = "TASK18_MAX_IDLE_HBM_MIB=4096 acquire_910c_node"
    assert text.count(old) + text.count(new) == 1
    formal.write_text(text.replace(old, new))
    manifest = stage / "inputs.sha256"
    entries = {key.strip(): value for value, key in (row.split(maxsplit=1) for row in manifest.read_text().splitlines())}
    for name in ("launch.sh", "launch-review.json", "name", "model.path", "run_sglang_a3_tail_formal.sh"):
        entries[name] = digest(stage / name)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=stage, check=True)
    subprocess.run(["bash", "-n", launcher.name, formal.name], cwd=stage, check=True)
    return {"mounts_rebound": len(changed), "source_launch_sha256": expected["candidate_launch_sha256"],
            "rebound_launch_sha256": digest(launcher), "engine_arguments_unchanged": True,
            "cached_inputs_sha256": digest(manifest), "model_index_sha256": MODEL_INDEX}


def run(root, model):
    assert digest(model / "quant_model_weights.safetensors.index.json") == MODEL_INDEX
    proof = json.loads((root / "pair-proofs.json").read_bytes())
    comparisons = {role: rebind(root / role, model, proof[role]) for role in ("control", "candidate")}
    print(json.dumps(comparisons, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.model.resolve(strict=True))
