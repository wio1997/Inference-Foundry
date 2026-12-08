"""Apply matched MegaMoE mounts to two fresh SGLang formal stages."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex

from prepare_target_verify_graph_mega_moe import BASELINES, GRAPH_ONLY, PROVIDER, SRT, TARGETS


ROUTED_ADAPTER = f"{SRT}/hardware_backend/npu/moe/sglang_mega_moe_routed.py"
ROUTED_ADAPTER_SHA = "42cc472f1bbb91016ab38a211411ed73483320a04d8d5b3d34ee70981069675a"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mount_index(argv, destination):
    return [i for i in range(1, argv.index("--entrypoint"))
            if argv[i - 1] == "-v" and argv[i].endswith(f":{destination}:ro")]


def load_stage(stage):
    launch = stage / "launch.sh"
    review = json.loads((stage / "launch-review.json").read_bytes())
    if digest(launch) != review["formal_launch_sha256"]:
        raise ValueError(f"The reviewed launch changed in {stage.name}")
    argv = shlex.split(launch.read_text())
    if argv[argv.index("--entrypoint") + 2] != IMAGE:
        raise ValueError("Unexpected baseline image")
    return argv, review


def normalize(argv, stage):
    name = (stage / "name").read_text().strip()
    return [arg.replace(str(stage), "<stage>").replace(name, "<container>") for arg in argv]


def verify(control, candidate, overlay):
    record = json.loads((overlay / "overlay.json").read_bytes())
    launchers = []
    control_review = None
    for stage, option in ((control, "0"), (candidate, "1")):
        argv, review = load_stage(stage)
        if control_review is None:
            control_review = review
        keys = ("baseline_launch_sha256", "input_manifest_sha256",
                "measured_source_manifest_sha256", "bounded_readiness_gate")
        if any(review[key] != control_review[key] for key in keys):
            raise ValueError("The stages use different input or service assets")
        model_mount, = mount_index(argv, "/model")
        model = Path((stage / "model.path").read_text().strip()).resolve(strict=True)
        assets = json.loads((stage / "runtime/assets-state.json").read_bytes())
        if (assets["phase"] != "assets_prepared" or Path(assets["model"]) != model
                or Path(argv[model_mount].split(":", 1)[0]).resolve(strict=True) != model):
            raise ValueError("The benchmark and serving model must match")
        for name, destination in TARGETS.items():
            index, = mount_index(argv, destination)
            if argv[index] != f"{overlay / name}:{destination}:ro":
                raise ValueError(f"Unexpected mount for {name}")
            if digest(overlay / name) != record["overlays"][name]["sha256"]:
                raise ValueError(f"The generated input changed for {name}")
        adapter, = mount_index(argv, ROUTED_ADAPTER)
        if digest(Path(argv[adapter].split(":", 1)[0])) != ROUTED_ADAPTER_SHA:
            raise ValueError("The routed adapter differs from its device-qualified revision")
        if argv.count(f"{GRAPH_ONLY}=1") != 1 or argv.count(f"{PROVIDER}={option}") != 1:
            raise ValueError("The graph-only provider switch is wrong")
        launchers.append(normalize(argv, stage))
    first, second = launchers
    if len(first) != len(second):
        raise ValueError("The two launches have different argument counts")
    changes = [(a, b) for a, b in zip(first, second) if a != b]
    if changes != [(f"{PROVIDER}=0", f"{PROVIDER}=1")]:
        raise ValueError(f"Unexpected differences beyond {PROVIDER}")
    return {stage.name: digest(stage / "launch.sh") for stage in (control, candidate)}


def stage_pair(control, candidate, overlay):
    if control == candidate:
        raise ValueError("Expected independent formal stages")
    for stage, option in ((control, "0"), (candidate, "1")):
        if (stage / "formal.phase").exists() or (stage / "formal.exit").exists():
            raise ValueError(f"Already used for formal work: {stage.name}")
        argv, review = load_stage(stage)
        if argv.count(f"{PROVIDER}=0") != 1 or any(arg.startswith(f"{GRAPH_ONLY}=") for arg in argv):
            raise ValueError("Expected the unchanged native provider configuration")
        argv[argv.index(f"{PROVIDER}=0")] = f"{PROVIDER}={option}"
        for name, destination in TARGETS.items():
            mounted = mount_index(argv, destination)
            spec = f"{overlay / name}:{destination}:ro"
            if name == "fuseep_dsv41.py":
                index, = mounted
                if digest(Path(argv[index].split(":", 1)[0])) != BASELINES[name]:
                    raise ValueError("Unexpected input FuseEP provider")
                argv[index] = spec
            elif not mounted:
                entrypoint = argv.index("--entrypoint")
                argv[entrypoint:entrypoint] = ["-v", spec]
            else:
                raise ValueError("Unexpected existing Decode graph override")
        entrypoint = argv.index("--entrypoint")
        argv[entrypoint:entrypoint] = ["-e", f"{GRAPH_ONLY}=1"]
        launch = stage / "launch.sh"
        launch.write_text(shlex.join(argv) + "\n")
        review["formal_launch_sha256"] = digest(launch)
        (stage / "launch-review.json").write_text(json.dumps(review, indent=2) + "\n")
    return verify(control, candidate, overlay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("stage", "verify"))
    for argument in ("control", "candidate", "overlay"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    stages = [p.resolve(strict=True) for p in (args.control, args.candidate, args.overlay)]
    outcome = (stage_pair if args.operation == "stage" else verify)(*stages)
    print(json.dumps(outcome, indent=2))
