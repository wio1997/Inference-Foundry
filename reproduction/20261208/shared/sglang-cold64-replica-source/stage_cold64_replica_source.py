"""Capture sender histograms from the currently accepted cold-64K peer deployment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from stage_graph_query_readback import stage as clone_formal
from stage_fuseep_batch_validation_formal import digest, read_manifest


PINS = (
    "940929e90a92fa11f5d5b028c4e0c7bcabdd0d28ddbd9d988f33ee48bc6b0e68",
    "03d34836142b0ea2dfed9bdf8a3653756cab9d88e12e3c5fd853b974e35b9e89",
    "b655c7daf9c44bc9845061c2599cc4154de6537c290d10e6948423311b1f30af",
)
WRAPPER = "30a95e29c3d88032bd683f98a5830d271b9ece171ad3d57ceb7d48e21c2c26de"
WRAPPER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
OBSERVER = "cold64_replica_route_observer.py"


def edit(text, replacements, label):
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f"Unexpected source anchor {old!r}")
        text = text.replace(old, new, 1)
    compile(text, label, "exec")
    return text


def stage(control, candidate, observer):
    proof = clone_formal(control, candidate, *PINS, build_backend=None, run_label="cold64-replica-source")
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    item, = (item for item in args if item.endswith(WRAPPER_MOUNT + ":ro"))
    wrapper = Path(item.split(":", 1)[0]).resolve(strict=True)
    wrapper.relative_to(candidate)
    if digest(wrapper) != WRAPPER:
        raise ValueError("The selected FuseEP module differs")
    captured = candidate / "runtime/fuseep-rank-skew"
    captured.mkdir()
    module = wrapper.parent / OBSERVER
    module.write_text(edit(observer.read_text(), (
        ('(131072, "formal", "before_CLI")', '(65536, "formal", "before_CLI")'),
        ('_LAYER_SAMPLES = {0, 9, 19, 20, 29, 39}', '_LAYER_SAMPLES = {0, 9, 19}'),
        ('_BATCH_SAMPLES = {4, 12, 20, 28, 36, 44, 52, 60}', '_BATCH_SAMPLES = set(range(0, 64, 3))'),
        ('if extend and global_tokens and max(global_tokens) > 128:',
         'if extend and tuple(global_tokens or ()) == (8192, 8192, 8192, 8192):'),
        ('0 <= time() - start <= 48', '0 <= time() - start <= 85'),
    ), OBSERVER))
    source = edit(wrapper.read_text(), (
        ("from pathlib import Path\n", "from pathlib import Path\nimport cold64_replica_route_observer as replica_observer\n"),
        ("    global_tokens = get_dp_global_num_tokens()\n", """    global_tokens = get_dp_global_num_tokens()
    route_sample = None
    if routing_contract == (400, 6):
        route_sample = replica_observer.sample(layer.layer_id, global_tokens, group.rank(),
                                               get_is_extend_in_batch(), hidden_states.shape[0])
"""),
        ("        torch.ops.sglang_dsv41_fused.dispatch(\n", """        route_before = replica_observer.before_dispatch(route_sample, capacity)
        torch.ops.sglang_dsv41_fused.dispatch(
"""),
        ("            out, counts,\n        )\n    return out\n", """            out, counts,
        )
        replica_observer.after_dispatch(route_sample, route_before, ids, active, counts)
    return out
"""),
    ), wrapper.name)
    wrapper.write_text(source)
    entry = args.index("--entrypoint")
    args[entry:entry] = ["-v", f"{module}:/sgl-workspace/sglang/python/{OBSERVER}:ro"]
    launch.write_text(shlex.join(args) + "\n")
    launch_review = candidate / "launch-review.json"
    details = json.loads(launch_review.read_bytes())
    details["formal_launch_sha256"] = digest(launch)
    launch_review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for p in (module, wrapper, launch, launch_review):
        entries[p.relative_to(candidate).as_posix()] = sha256(p.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(entries.items())))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "candidate_launch_sha256": digest(launch), "live_wrapper_sha256": digest(wrapper),
            "observer_sha256": digest(module), "formal_scoring_eligible": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "observer"):
        parser.add_argument(name, type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
