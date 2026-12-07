"""Relocate a staged SGLang pair after its original manifest has been checked."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil


def checksum(path):
    digest = sha256()
    with path.open("rb") as source:
        for data in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def copy_pair_runtime(source, target):
    shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns(
        "__pycache__", "client-tmp", "server.log", "results", "mixed-trace.*",
        "sglang_penalty133", "combined_qli_validation", "refill_route_audit.jsonl",
        "refill_completion_publication.jsonl",
    ))
    for directory in ("combined_qli_validation", "sglang_penalty133/tmp",
                      "sglang_penalty133/logs/ascend", "sglang_penalty133/ascend"):
        (target / directory).mkdir(parents=True)


def copy_pair_for_retry(source, target):
    if (source / "pair.exit").read_text().strip() != "76":
        raise ValueError("Retry requires a terminal service startup failure")
    active = (source / "active-arm").read_text().strip()
    if active != "original" or (source / active / "health.txt").exists():
        raise ValueError("Retry requires the first arm to have stopped before health readiness")
    server_log = source / active / "runtime/baseline/sglang/server.log"
    with server_log.open() as log:
        if not any("RuntimeError: G95 mapping audit: receipt already exists" in line for line in log):
            raise ValueError("The stopped run did not encounter the stale mapping receipt")

    target.mkdir()
    names = [line.split("  ", maxsplit=1)[1] for line in (source / "preparation.sha256").read_text().splitlines()]
    for name in names + ["preparation.sha256", "ep16-probe.jsonl", "ep16-probe.sha256"]:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, destination)
    for variant in ("original", "mega-moe"):
        copy_pair_runtime(source / variant / "runtime", target / variant / "runtime")
    return relocate(target, Path((source / "model.path").read_text().strip()).resolve(strict=True))


def relocate(stage, model):
    manifest = stage / "preparation.sha256"
    original_manifest = manifest.read_text()
    members = []
    for line in original_manifest.splitlines():
        expected, member = line.split("  ", maxsplit=1)
        if checksum(stage / member) != expected:
            raise ValueError(f"Preparation manifest mismatch for {member}")
        members.append(member)

    data = json.loads((stage / "cold-data-qualification.json").read_text())["original"]
    original_model = (stage / "model.path").read_text().strip()
    original_stage = Path((stage / "original/runtime.path").read_text().strip()).parents[1]
    if original_stage == stage:
        raise ValueError("Expected a pair copied from another root")
    proof_digest = (stage / "ep16-probe.sha256").read_text().split()[0]
    if checksum(stage / "ep16-probe.jsonl") != proof_digest:
        raise ValueError("The EP16 device proof changed during transfer")

    normalized = []
    planned = []
    for variant in ("original", "mega-moe"):
        arm = stage / variant
        runtime = arm / "runtime"
        for phase, expected in data.items():
            if checksum(runtime / "datasets" / f"{phase}_input_262144.jsonl") != expected:
                raise ValueError(f"Frozen {phase} inputs failed the receipt for {variant}")
        name = (arm / "name").read_text().strip()
        argv = shlex.split((arm / "launch.sh").read_text())
        relocated = [token.replace(str(original_stage), str(stage)).replace(original_model, str(model))
                     for token in argv]
        for index, token in enumerate(relocated):
            if index and relocated[index - 1] in ("-v", "--volume"):
                host = token.split(":", maxsplit=1)[0]
                if not Path(host).exists():
                    raise ValueError(f"Missing mount at relocated host: {Path(host).name}")
        normalized.append([token.replace(str(runtime), "<RUNTIME>").replace(name, "<CONTAINER>")
                           for token in relocated])
        planned.append((arm, runtime, relocated))

    left, right = normalized
    differences = [(a, b) for a, b in zip(left, right) if a != b]
    if len(left) != len(right) or differences != [
        ("SGLANG_DSV41_ROUTED_MEGA_MOE=0", "SGLANG_DSV41_ROUTED_MEGA_MOE=1"),
    ]:
        raise ValueError("Relocated arms differ beyond the routed MegaMoE switch")

    (stage / "preparation.original.sha256").write_text(original_manifest)
    (stage / "model.path").write_text(str(model) + "\n")
    for arm, runtime, args in planned:
        (arm / "runtime.path").write_text(str(runtime) + "\n")
        (arm / "launch.sh").write_text(shlex.join(args) + "\n")
    manifest.write_text("".join(f"{checksum(stage / member)}  {member}\n" for member in members))
    return {"original_manifest": checksum(stage / "preparation.original.sha256"),
            "relocated_manifest": checksum(manifest), "only_launch_difference": differences[0],
            "dataset_sha256": data, "ep16_proof_sha256": proof_digest}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("model", nargs="?", type=Path)
    cli.add_argument("--retry-from", type=Path)
    args = cli.parse_args()
    if (args.model is None) == (args.retry_from is None):
        cli.error("pass a model path or --retry-from")
    if args.retry_from:
        receipt = copy_pair_for_retry(args.retry_from.resolve(strict=True), args.stage.resolve())
    else:
        receipt = relocate(args.stage.resolve(strict=True), args.model.resolve(strict=True))
    print(json.dumps(receipt, indent=2))
