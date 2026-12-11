"""Stage a narrow same-DP remap on the frozen peer cold-64K launch."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from stage_graph_query_readback import stage as clone_formal
from stage_fuseep_batch_validation_formal import digest, read_manifest


PINS = (
    "940929e90a92fa11f5d5b028c4e0c7bcabdd0d28ddbd9d988f33ee48bc6b0e68",
    "03d34836142b0ea2dfed9bdf8a3653756cab9d88e12e3c5fd853b974e35b9e89",
    "b655c7daf9c44bc9845061c2599cc4154de6537c290d10e6948423311b1f30af",
)
WRAPPER = "30a95e29c3d88032bd683f98a5830d271b9ece171ad3d57ceb7d48e21c2c26de"
DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"


def stage(control, candidate, policy):
    payload = json.loads(policy.read_bytes())
    if not payload["rules"]:
        raise ValueError("No same-DP rule passed the cold-64K held-out capacity check")
    proof = clone_formal(control, candidate, *PINS, build_backend=None, run_label="same-dp-replica")
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    item, = (item for item in args if item.endswith(DESTINATION + ":ro"))
    wrapper = Path(item.split(":", 1)[0]).resolve(strict=True)
    wrapper.relative_to(candidate)
    if digest(wrapper) != WRAPPER:
        raise ValueError("Expected the exact FuseEP wrapper from the peer baseline")
    command = shlex.split(args[-1])
    map_path = Path(command[command.index("--init-expert-location") + 1]).relative_to("/task")
    if payload["placement_sha256"] != digest(candidate / "runtime" / map_path):
        raise ValueError("Calibrated rule does not match the peer expert mapping")
    source = wrapper.read_text()
    changes = (
        ("from pathlib import Path\n", "from pathlib import Path\nimport fuseep_same_dp_replicas as same_dp_replicas\n"),
        ("    global_tokens = get_dp_global_num_tokens()\n", """    global_tokens = get_dp_global_num_tokens()
    if routing_contract == (400, 6):
        same_dp_replicas.warm_once(hidden_states.device, layer.layer_id, group.rank())
"""),
        ("        if exact:\n            capacity = exact_received_capacity", """        if exact:
            same_dp_replicas.remap_inplace(ids, active, layer.layer_id, global_tokens, group.rank())
            capacity = exact_received_capacity"""),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected FuseEP anchor {old!r}")
        source = source.replace(old, new, 1)
    compile(source, wrapper.name, "exec")
    wrapper.write_text(source)
    helper = wrapper.parent / "fuseep_same_dp_replicas.py"
    copyfile(Path(__file__).with_name(helper.name), helper)
    recorded_policy = candidate / "runtime/same-dp-replica-policy.json"
    copyfile(policy, recorded_policy)
    ip = args.index("--entrypoint")
    args[ip:ip] = ["-v", f"{helper}:/sgl-workspace/sglang/python/{helper.name}:ro",
                   "-e", "SGLANG_TASK18_SAME_DP_REPLICA_POLICY=/task/same-dp-replica-policy.json"]
    launch.write_text(shlex.join(args) + "\n")
    launch_review = candidate / "launch-review.json"
    details = json.loads(launch_review.read_text())
    details["formal_launch_sha256"] = digest(launch)
    launch_review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (wrapper, helper, recorded_policy, launch_review, launch):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(entries.items())))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "candidate_launch_sha256": digest(launch), "wrapper_sha256": digest(wrapper),
            "module_sha256": digest(helper), "policy_sha256": digest(recorded_policy),
            "selected_layers": [r["layer"] for r in payload["rules"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "policy"):
        parser.add_argument(name, type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
