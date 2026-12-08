"""Prepare an isolated cold 256K SGLang pair with only the Engram gate changed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex


QUEUE_SHA = "affa906ece2bcb22f5a638c687560cffd649a22622d34113d144adaaaa82d695"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
SWITCH = "SGLANG_NPU_FUSED_ENGRAM_GATE"
ENGRAM = "/sgl-workspace/sglang/python/sglang/srt/layers/engram.py"
GATE = "/sgl-workspace/sglang/python/sglang/kernels/ops/embeddings/engram_gate.py"
EXPECTED_MOUNTS = {
    ENGRAM: "abace56640df888985e2e43b8101b54f6b7a825e6a696579e1c379114f34c243",
    GATE: "e95a7bab9b5bebec43c753589252802bc055d3cd81bb2af6ccd765f16ef853a9",
}


def read_launch(stage):
    path = stage / "launch.sh"
    raw = path.read_bytes()
    review = json.loads((stage / "launch-review.json").read_bytes())
    if sha256(raw).hexdigest() != review["formal_launch_sha256"]:
        raise ValueError("The relocated launch differs from its verified manifest")
    argv = shlex.split(raw.decode())
    if argv[argv.index("--entrypoint") + 2] != IMAGE or "--enable-decoder-swa-bounded-replay" not in argv[-1]:
        raise ValueError("Expected the measured image and bounded-replay recipe")
    for dest, expected in EXPECTED_MOUNTS.items():
        mount, = [arg for i, arg in enumerate(argv) if i and argv[i - 1] == "-v" and arg.endswith(f":{dest}:ro")]
        if sha256(Path(mount.split(":", 1)[0]).read_bytes()).hexdigest() != expected:
            raise ValueError(f"The timed Engram source changed at {dest}")
    model = Path((stage / "model.path").read_text().strip()).resolve(strict=True)
    model_mount, = (arg for arg in argv if arg.endswith(":/model:ro"))
    if Path(model_mount.split(":", 1)[0]).resolve(strict=True) != model:
        raise ValueError("Serving and benchmark models differ")
    return argv, review


def verify(control, candidate, manifest):
    record = json.loads(manifest.read_bytes())
    if record["mounted_sha256"] != EXPECTED_MOUNTS:
        raise ValueError("Unexpected Engram mount manifest")
    normalized = []
    reviewed = []
    for stage, option in ((control, 0), (candidate, 1)):
        argv, review = read_launch(stage)
        switches = [item for item in argv if item.startswith(SWITCH + "=")]
        if switches != [f"{SWITCH}={option}"]:
            raise ValueError("The gate switch differs from the requested arm")
        cid = (stage / "name").read_text().strip()
        normalized.append([arg.replace(str(stage), "<stage>").replace(cid, "<container>") for arg in argv])
        reviewed.append(review)
    if any(reviewed[0][key] != reviewed[1][key] for key in
           ("baseline_launch_sha256", "input_manifest_sha256", "measured_source_manifest_sha256")):
        raise ValueError("The relocated stages use different frozen inputs")
    first, second = normalized
    changes = [(a, b) for a, b in zip(first, second) if a != b]
    if len(first) != len(second) or changes != [(f"{SWITCH}=0", f"{SWITCH}=1")]:
        raise ValueError("The two launches differ outside the Engram gate selection")
    return {"only_launch_difference": changes[0],
            "launch_sha256": {stage.name: review["formal_launch_sha256"]
                              for stage, review in zip((control, candidate), reviewed)}}


def prepare_arms(control, candidate, manifest):
    if control == candidate or any((p / "formal.phase").exists() for p in (control, candidate)):
        raise ValueError("Expected two fresh independent runs")
    argv, review = read_launch(candidate)
    if argv.count(f"{SWITCH}=0") != 1:
        raise ValueError("The base launch must use the qualified unfused gate")
    argv[argv.index(f"{SWITCH}=0")] = f"{SWITCH}=1"
    raw = (shlex.join(argv) + "\n").encode()
    (candidate / "launch.sh").write_bytes(raw)
    review["formal_launch_sha256"] = sha256(raw).hexdigest()
    (candidate / "launch-review.json").write_text(json.dumps(review, indent=2) + "\n")
    return verify(control, candidate, manifest)


def generate_queue(parent, output):
    raw = parent.read_bytes()
    if sha256(raw).hexdigest() != QUEUE_SHA:
        raise ValueError("Expected the prior measured isolated pair controller")
    text = raw.decode()
    changes = {
        "bind_target_verify_graph_pair.py": "bind_engram_gate_pair.py",
        "prepare_target_verify_graph_mega_moe.py ": "",
        "run_target_verify_graph_pair.sh": "run_engram_gate_pair.sh",
        "TASK18_MEGA_MOE_": "TASK18_ENGRAM_GATE_",
        "scoped-mega-moe": "fused-engram-gate",
        "graph-overlay/*": "gate-input.json",
        "/graph-overlay": "/gate-input.json",
    }
    for before, after in changes.items():
        if before not in text:
            raise ValueError(f"Queue template no longer contains {before}")
        text = text.replace(before, after)
    output.write_text(text)
    (output.parent / "gate-input.json").write_text(
        json.dumps({"mounted_sha256": EXPECTED_MOUNTS, "switch": SWITCH}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="operation", required=True)
    queue = commands.add_parser("queue")
    queue.add_argument("template", type=Path)
    queue.add_argument("output", type=Path)
    for name in ("stage", "verify"):
        command = commands.add_parser(name)
        for arg in ("control", "candidate", "manifest"):
            command.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.operation == "queue":
        generate_queue(args.template, args.output)
    else:
        fn = prepare_arms if args.operation == "stage" else verify
        print(json.dumps(fn(args.control.resolve(strict=True), args.candidate.resolve(strict=True),
                            args.manifest.resolve(strict=True)), indent=2))
