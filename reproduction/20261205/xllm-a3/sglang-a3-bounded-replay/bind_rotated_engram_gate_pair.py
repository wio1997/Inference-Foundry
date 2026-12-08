"""Attach the device-tested rotated Engram pair to two isolated SGLang stages."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil

from bind_engram_gate_pair import IMAGE, generate_queue
from prepare_sglang_rotated_engram_fusion import FLAG, KERNEL_SHA, UVA_SHA


PATHS = {
    "engram_npu_uva.py": ("compat/runtime/g33/engram_npu_uva.py", UVA_SHA),
    "engram_gate_a3.py": ("compat/runtime/g31/engram_gate_a3.py", KERNEL_SHA),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(stage):
    launch = stage / "launch.sh"
    review = json.loads((stage / "launch-review.json").read_bytes())
    if digest(launch) != review["formal_launch_sha256"]:
        raise ValueError("The relocated launch changed")
    argv = shlex.split(launch.read_text())
    if argv[argv.index("--entrypoint") + 2] != IMAGE or "--enable-decoder-swa-bounded-replay" not in argv[-1]:
        raise ValueError("Expected the bounded runtime with the measured image")
    paths, = [arg.split("=", 1)[1].split(":") for arg in argv if arg.startswith("PYTHONPATH=")]
    if paths.index("/task/compat/runtime/g33") >= paths.index("/task/compat/runtime/g31"):
        raise ValueError("The measured UVA adapter must precede g31 on PYTHONPATH")
    return argv, review


def tested_candidates(manifest):
    record = json.loads(manifest.read_bytes())
    if record.get("kind") != "rotated-engram-device-verified":
        raise ValueError("Expected device-qualified replacement files")
    provider = manifest.parent / "gate-candidate"
    files = {name: provider / name for name in PATHS}
    if any(digest(path) != record["candidate_sha256"][name] for name, path in files.items()):
        raise ValueError("A tested candidate file changed")
    return files


def verify(control, candidate, manifest):
    files = tested_candidates(manifest)
    normalized = []
    reviews = []
    for stage, setting in ((control, 0), (candidate, 1)):
        argv, review = load(stage)
        if [item for item in argv if item.startswith(FLAG + "=")] != [f"{FLAG}={setting}"]:
            raise ValueError("The rotated Engram switch differs from the requested arm")
        for name, (relative, _) in PATHS.items():
            if digest(stage / "runtime" / relative) != digest(files[name]):
                raise ValueError("A relocated candidate file differs from the device-tested version")
        name = (stage / "name").read_text().strip()
        normalized.append([arg.replace(str(stage), "<stage>").replace(name, "<container>") for arg in argv])
        reviews.append(review)
    if any(reviews[0][key] != reviews[1][key] for key in
           ("baseline_launch_sha256", "input_manifest_sha256", "measured_source_manifest_sha256")):
        raise ValueError("The pair does not have the same frozen inputs")
    original, contender = normalized
    differences = [(a, b) for a, b in zip(original, contender) if a != b]
    if len(original) != len(contender) or differences != [(f"{FLAG}=0", f"{FLAG}=1")]:
        raise ValueError("Another setting differs between the arms")
    return {"only_launch_difference": differences[0],
            "launch_sha256": {stage.name: review["formal_launch_sha256"]
                              for stage, review in zip((control, candidate), reviews)}}


def attach(control, candidate, manifest):
    files = tested_candidates(manifest)
    for stage, setting in ((control, 0), (candidate, 1)):
        if (stage / "formal.phase").exists():
            raise ValueError("Expected a fresh run before device allocation")
        argv, review = load(stage)
        if any(arg.startswith(FLAG + "=") for arg in argv):
            raise ValueError("Unexpected existing rotated Engram switch")
        for name, (relative, expected) in PATHS.items():
            path = stage / "runtime" / relative
            if path.is_symlink() or digest(path) != expected:
                raise ValueError(f"Unexpected Engram parent at {relative}")
            shutil.copyfile(files[name], path)
        entry = argv.index("--entrypoint")
        argv[entry:entry] = ["-e", f"{FLAG}={setting}"]
        raw = (shlex.join(argv) + "\n").encode()
        (stage / "launch.sh").write_bytes(raw)
        review["formal_launch_sha256"] = sha256(raw).hexdigest()
        (stage / "launch-review.json").write_text(json.dumps(review, indent=2) + "\n")
    return verify(control, candidate, manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="operation", required=True)
    gen = commands.add_parser("queue")
    gen.add_argument("template", type=Path)
    gen.add_argument("output", type=Path)
    for name in ("stage", "verify"):
        sub = commands.add_parser(name)
        for arg in ("control", "candidate", "manifest"):
            sub.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.operation == "queue":
        generate_queue(args.template, args.output)
        text = args.output.read_text().replace("bind_engram_gate_pair.py", "bind_rotated_engram_gate_pair.py")
        args.output.write_text(text)
    else:
        fn = attach if args.operation == "stage" else verify
        print(json.dumps(fn(*(p.resolve(strict=True) for p in (args.control, args.candidate, args.manifest))), indent=2))
