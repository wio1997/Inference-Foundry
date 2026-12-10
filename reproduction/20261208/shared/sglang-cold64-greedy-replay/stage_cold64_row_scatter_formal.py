"""Bind deterministic HCCL and the optional row scatter to the frozen cold 64K run."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

from stage_cold64_layer_replay import (
    DESTINATION, IMAGE, MODEL, bind_hc_reduce_scatter, bind_wo_b_partial,
    digest, normalized_launch, selected_hc_module,
)
from stage_graph_query_readback import stage as clone_formal


def stage(control, candidate, accepted_hash, launch_hash, inputs_hash, row_scatter):
    label = "deterministic-row-scatter" if row_scatter else "deterministic-all-reduce"
    proof = clone_formal(control, candidate, accepted_hash, launch_hash, inputs_hash,
                         build_backend=None, run_label=label)
    manifest = candidate / "inputs.sha256"
    entries = {}
    for line in manifest.read_text().splitlines():
        pin, name = line.split(maxsplit=1)
        entries[name] = pin
    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    original = shlex.split((control / "launch.sh").read_text())
    assert normalized_launch(original, control) == normalized_launch(args, candidate)
    assert not any(value.startswith("HCCL_DETERMINISTIC=") for value in args)
    idx = args.index(IMAGE)
    args[idx:idx] = ["-e", "HCCL_DETERMINISTIC=true"]
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    notes = json.loads(review.read_bytes())
    notes["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(notes, indent=2) + "\n")
    changed = [launcher, review]

    if row_scatter:
        model_path, = (token.split(":")[0] for token in args if token.endswith(f":{DESTINATION}:ro"))
        model = Path(model_path)
        assert digest(model) == MODEL and not model.is_symlink()
        hc = selected_hc_module(candidate, args)
        assert not hc.is_symlink()
        for path, source in ((model, bind_wo_b_partial(model.read_text())),
                             (hc, bind_hc_reduce_scatter(hc.read_text(), diagnostics=False))):
            compile(source, str(path), "exec")
            path.write_text(source)
            changed.append(path)

    for path in changed:
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["bash", "-n", launcher], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {
        **proof, "candidate_launch_sha256": digest(launcher),
        "hccl_deterministic": "true", "row_reduce_scatter": row_scatter,
        "changed_files": {path.relative_to(candidate).as_posix(): digest(path) for path in changed},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("accepted_hash")
    p.add_argument("launch_hash")
    p.add_argument("inputs_hash")
    a = p.parse_args()
    variant = os.environ["TASK18_FORMAL_ATTENTION_REDUCTION"]
    if variant not in {"all-reduce", "reduce-scatter"}:
        p.error("Expected all-reduce or reduce-scatter")
    print(json.dumps(stage(a.control.resolve(strict=True), a.candidate.resolve(strict=True),
                           a.accepted_hash, a.launch_hash, a.inputs_hash, variant == "reduce-scatter"),
                     indent=2))
