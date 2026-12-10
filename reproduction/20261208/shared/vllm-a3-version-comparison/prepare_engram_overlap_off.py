"""Prepare the selected vLLM 0.34 cold-32K recipe with synchronous Engram preparation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess


RUNTIME = Path("foundry-runs/spec4/runtime")
IMAGE = "sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30"
FROZEN = "7d547e74fff8f671ed66989c04ce7c4eb151a045cc87b4d735c7c8e881a654c7"
OPTION = "multistream_engram_overlap"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(source, output, model):
    assert (source / "reference.exit").read_text().strip() == "0"
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "SHA256SUMS"], cwd=source, check=True)
    manifest = [line.split(maxsplit=1)[1] for line in (source / "SHA256SUMS").read_text().splitlines()]
    original, runtime = source / RUNTIME, output / RUNTIME
    shutil.copytree(original, runtime, symlinks=True, ignore=shutil.ignore_patterns(
        "results", "baseline", "client-tmp", "__pycache__", "vllm_native134",
    ))
    seed = Path("vllm_native134/cache/triton")
    assert not any(path.is_symlink() for path in (original / seed).rglob("*"))
    shutil.copytree(original / seed, runtime / seed, ignore=shutil.ignore_patterns("*.lock", "*.tmp"))
    seeded_files = sum(path.is_file() for path in (runtime / seed).rglob("*"))
    assert seeded_files
    for subdir in ("cache/hf", "cache/torch_extensions", "tmp/pycache", "logs/ascend", "ascend"):
        (runtime / "vllm_native134" / subdir).mkdir(parents=True, exist_ok=True)
    (runtime.parent / "prepared.json").write_text(json.dumps({"runtimes": {"vllm": str(runtime)}}) + "\n")
    (output / "foundry-reference-verified").symlink_to((source / "foundry-reference-verified").resolve(strict=True))
    for relative in manifest:
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, path)

    launch = output / "launch-four-proposals.sh"
    argv = shlex.split(launch.read_text())
    before, flags = argv[-1].split("exec vllm serve", 1)
    original_flags = shlex.split(flags)
    option_index = original_flags.index("--additional-config") + 1
    config = json.loads(original_flags[option_index])
    assert config[OPTION] is True and argv.count(IMAGE) == 1
    anchor = f'"{OPTION}":true'
    assert flags.count(anchor) == 1
    new_flags = flags.replace(anchor, f'"{OPTION}":false', 1)
    new_args = shlex.split(new_flags)
    assert new_args[:option_index] == original_flags[:option_index]
    assert new_args[option_index + 1:] == original_flags[option_index + 1:]
    assert json.loads(new_args[option_index]) == {**config, OPTION: False}
    ready_config = output / "deployment/vllm-extra-expected.json"
    ready = json.loads(ready_config.read_bytes())
    assert ready[OPTION] is True
    ready[OPTION] = False
    ready_config.write_text(json.dumps(ready, indent=2) + "\n")
    name = "task18-vllm034-engram-sync-" + output.parent.name.rsplit(".", 1)[-1]
    argv = [arg.replace(str(original), str(runtime)) for arg in argv]
    argv[argv.index("--name") + 1] = name
    argv[-1] = before.replace(str(original), str(runtime)) + "exec vllm serve" + new_flags
    launch.write_text(shlex.join(argv) + "\n")

    runner = output / "run_vllm_four_proposals.sh"
    body = runner.read_text()
    anchor = ' --benchmark-lock "$benchmark_lock" --execute'
    assert body.count(anchor) == 1 and "--profiles" not in body
    runner.write_text(body.replace(anchor, ' --benchmark-lock "$benchmark_lock" --profiles 32768 --execute', 1))
    for path in (launch, runner):
        subprocess.run(["bash", "-n", str(path)], check=True)
    datasets = original / "datasets/manifest.json"
    assert digest(datasets) == digest(runtime / "datasets/manifest.json") == FROZEN
    verifier = output / "verify_vllm_reference_runtime.py"
    with (output / "benchmark-preflight.json").open("wb") as stdout:
        subprocess.run(["python3", "-B", str(verifier), str(runtime), str(model), str(datasets)],
                       cwd=output, check=True, stdout=stdout)
    result = {
        "scope": "Cold 32K, C16, 1024 output, four DSpark proposals, same 0.34 official A3 image.",
        "candidate_image_id": IMAGE, "candidate_container_name": name,
        "candidate_launch_sha256": digest(launch), "reference_launch_sha256": digest(source / launch.name),
        "original_flags_sha256": sha256(flags.encode()).hexdigest(),
        "candidate_flags_sha256": sha256(new_flags.encode()).hexdigest(),
        "only_serving_option_change": {OPTION: [True, False]},
        "ready_additional_config_sha256": digest(ready_config),
        "dataset_manifest_sha256": FROZEN, "seeded_triton_files": seeded_files,
    }
    (output / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "SHA256SUMS").write_text("".join(f"{digest(output / path)}  {path}\n" for path in manifest))
    (output / "preflight.exit").write_text("0\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "model"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source.resolve(strict=True), args.output.resolve(),
                             args.model.resolve(strict=True)), indent=2))
