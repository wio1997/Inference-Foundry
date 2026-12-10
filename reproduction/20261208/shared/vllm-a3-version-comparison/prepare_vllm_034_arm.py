"""Copy the qualified 0.32 four-proposal arm and change the service image."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess


OLD = "sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c"
NEW = "sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30"
FLAGS = "8ec6000873e3505ca5bf5d72a5b37c2997ee57ddb9689a5042aaa5d8487a2a55"
FROZEN = "7d547e74fff8f671ed66989c04ce7c4eb151a045cc87b4d735c7c8e881a654c7"
SCRIPTS = (
    "run_spec4_on_reference_host.sh", "run_vllm_four_proposals.sh", "check_ready.py",
    "verify_vllm_reference_runtime.py", "acquire_910c_node.sh", "check_recent_ascend_containers.py",
)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected qualified image configuration anchor: {old}")
    return text.replace(old, new, 1)


def stage(reference, destination, model):
    if (reference / "preflight.exit").read_text().strip() != "0":
        raise ValueError("Expected a qualified and preflighted 0.32 service fixture")
    prepared_path = reference / "foundry-runs/spec4/prepared.json"
    old_runtime = Path(json.loads(prepared_path.read_bytes())["runtimes"]["vllm"]).resolve(strict=True)
    new_runtime = destination / "foundry-runs/spec4/runtime"
    shutil.copytree(old_runtime, new_runtime, symlinks=True, ignore=shutil.ignore_patterns(
        "baseline", "results", "client-tmp", "__pycache__", "triton-cache", "torch-extensions",
        "vllm_native134",
    ))
    for relative in ("cache/hf", "cache/triton", "cache/torch_extensions", "tmp/pycache", "logs/ascend", "ascend"):
        (new_runtime / "vllm_native134" / relative).mkdir(parents=True)
    (destination / "foundry-reference-verified").symlink_to((reference / "foundry-reference-verified").resolve(strict=True))
    for name in SCRIPTS:
        shutil.copy2(reference / name, destination / name)
    shutil.copytree(reference / "deployment", destination / "deployment")

    previous = shlex.split((reference / "launch-four-proposals.sh").read_text())
    flags = previous[-1].split("exec vllm serve", 1)[1]
    if sha256(flags.encode()).hexdigest() != FLAGS or previous.count(OLD) != 1:
        raise ValueError("The 0.32 serving flags differ from the accepted four-proposal arm")
    candidate = [
        replace_once(arg, str(old_runtime), str(new_runtime)) if str(old_runtime) in arg else arg
        for arg in previous
    ]
    candidate[candidate.index(OLD)] = NEW
    name = "task18-vllm034-spec4-" + destination.parent.name.rsplit(".", 1)[-1]
    candidate[candidate.index("--name") + 1] = name
    before = candidate[-1].split("exec vllm serve", 1)[0]
    if "/usr/local/Ascend/cann-9.2.1/set_env.sh" in before:
        candidate[-1] = replace_once(candidate[-1], "/usr/local/Ascend/cann-9.2.1/set_env.sh",
                                     "/usr/local/Ascend/cann-9.3.0/set_env.sh")
    assert candidate[-1].split("exec vllm serve", 1)[1] == flags
    (destination / "launch-four-proposals.sh").write_text(shlex.join(candidate) + "\n")
    for name in ("run_vllm_four_proposals.sh", "deployment/vllm-docker.json", "foundry-runs/spec4/runtime/run_benchmark.py"):
        source = destination / name
        source.write_text(replace_once(source.read_text(), OLD, NEW))

    (new_runtime.parent / "prepared.json").write_text(json.dumps({"runtimes": {"vllm": str(new_runtime)}}) + "\n")
    expected = old_runtime / "datasets/manifest.json"
    assert sha256(expected.read_bytes()).hexdigest() == FROZEN
    for script in ("launch-four-proposals.sh", "run_vllm_four_proposals.sh"):
        subprocess.run(["bash", "-n", script], cwd=destination, check=True)
    verifier = destination / "verify_vllm_reference_runtime.py"
    with (destination / "benchmark-preflight.json").open("wb") as stdout:
        subprocess.run(["python3", "-B", str(verifier), str(new_runtime), str(model), str(expected)],
                       cwd=destination, check=True, stdout=stdout)
    proof = {"serving_flags_sha256": FLAGS, "dataset_manifest_sha256": FROZEN,
             "control_image_id": OLD, "candidate_image_id": NEW,
             "candidate_container_name": candidate[candidate.index("--name") + 1],
             "candidate_launch_sha256": sha256((destination / "launch-four-proposals.sh").read_bytes()).hexdigest(),
             "scope": "Cold C16 32/64/128/256K, four fixed proposals and 1024 output. Serving parameters unchanged."}
    (destination / "preflight.json").write_text(json.dumps(proof, indent=2) + "\n")
    files = sorted([*destination.glob("*.sh"), *destination.glob("*.py"),
                    *(destination / "deployment").glob("*.json"),
                    destination / "benchmark-preflight.json", destination / "preflight.json"])
    (destination / "SHA256SUMS").write_text("".join(
        f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(destination)}\n" for path in files
    ))
    (destination / "preflight.exit").write_text("0\n")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "destination", "model"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.reference.resolve(strict=True), args.destination.resolve(),
                           args.model.resolve(strict=True)), indent=2))
