"""Stage the pinned primary vLLM reference with one private Decode profiler."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess


IMAGE = "sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30"
LAUNCH = "0ee41a61ce7bb6a5230364b989242a7225a84fdc53483f0ae21c44a4e1451731"
WORKER = "776840bc95217c787844399c74e275c2f76b6e48bae4462a4456b50d52da584d"
FROZEN = "7d547e74fff8f671ed66989c04ce7c4eb151a045cc87b4d735c7c8e881a654c7"
TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/worker"
RUNTIME = Path("foundry-runs/spec4/runtime")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def patch_worker(original):
    assert digest(original) == WORKER
    text = original.read_text()
    worker, = (node for node in ast.parse(text).body
               if isinstance(node, ast.ClassDef) and node.name == "NPUWorker")
    methods = {method.name: [arg.arg for arg in method.args.args] for method in worker.body
               if isinstance(method, ast.FunctionDef)}
    assert methods["execute_model"] == ["self", "scheduler_output"]
    assert methods["sample_tokens"] == ["self", "grammar_output"]
    return (text + "\nfrom vllm_ascend.worker.task18_decode_profile import install as _task18_install\n"
            "_task18_install(NPUWorker)\n")


def prepare(control, arm, source, model, profile_device):
    assert 0 <= profile_device < 16
    assert (control / "comparison.exit").read_text().strip() == "0"
    proof = json.loads((control / "version-audit.log").read_bytes())
    assert proof["eight_raw_request_phases_verified"]
    original = control / "arm"
    assert digest(original / "launch-four-proposals.sh") == LAUNCH
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "SHA256SUMS"], cwd=original, check=True)
    files = [line.split(maxsplit=1)[1] for line in (original / "SHA256SUMS").read_text().splitlines()]
    old_runtime, runtime = original / RUNTIME, arm / RUNTIME
    shutil.copytree(old_runtime, runtime, symlinks=True, ignore=shutil.ignore_patterns(
        "results", "baseline", "client-tmp", "__pycache__", "vllm_native134",
    ))
    seed = Path("vllm_native134/cache/triton")
    assert not any(path.is_symlink() for path in (old_runtime / seed).rglob("*"))
    shutil.copytree(old_runtime / seed, runtime / seed, ignore=shutil.ignore_patterns("*.lock", "*.tmp"))
    seeded = sum(f.is_file() for f in (runtime / seed).rglob("*"))
    assert seeded
    for subdir in ("cache/hf", "cache/torch_extensions", "tmp/pycache", "logs/ascend", "ascend"):
        (runtime / "vllm_native134" / subdir).mkdir(parents=True, exist_ok=True)
    (runtime / "task18-decode-profile").mkdir()
    (runtime.parent / "prepared.json").write_text(json.dumps({"runtimes": {"vllm": str(runtime)}}) + "\n")
    (arm / "foundry-reference-verified").symlink_to((original / "foundry-reference-verified").resolve(strict=True))
    for relative in files:
        dest = arm / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original / relative, dest)
    module = arm / "task18_decode_profile.py"
    shutil.copy2(source / module.name, module)
    worker = arm / "worker-profile.py"
    worker.write_text(patch_worker(source / "original-worker.py"))
    for path in (module, worker):
        compile(path.read_bytes(), path.name, "exec")

    launcher = arm / "launch-four-proposals.sh"
    args = [part.replace(str(old_runtime), str(runtime)) for part in shlex.split(launcher.read_text())]
    launcher_name = "task18-vllm034-cold128-decode-" + arm.parent.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = launcher_name
    image_at = args.index(IMAGE)
    assert args[-1].split("exec vllm serve", 1)[1] == shlex.split((original / launcher.name).read_text())[-1].split("exec vllm serve", 1)[1]
    entry = args.index("--entrypoint")
    assert entry < image_at
    args[entry:entry] = [
        "-v", f"{module}:{TARGET}/task18_decode_profile.py:ro",
        "-v", f"{worker}:{TARGET}/worker.py:ro",
        "-e", "TASK18_VLLM_DECODE_PROFILE_DIR=/task/task18-decode-profile",
        "-e", f"TASK18_VLLM_DECODE_PROFILE_DEVICE={profile_device}",
    ]
    launcher.write_text(shlex.join(args) + "\n")
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    manifest = old_runtime / "datasets/manifest.json"
    assert digest(manifest) == digest(runtime / "datasets/manifest.json") == FROZEN
    with (arm / "benchmark-preflight.json").open("wb") as stdout:
        subprocess.run(["python3", "-B", str(arm / "verify_vllm_reference_runtime.py"),
                        str(runtime), str(model), str(manifest)], cwd=arm, check=True, stdout=stdout)
    metadata = {
        "scope": "vLLM 0.34 on the primary 910C, cold 128K diagnostic with unchanged serving flags.",
        "candidate_image_id": IMAGE, "candidate_container_name": launcher_name,
        "candidate_launch_sha256": digest(launcher), "reference_launch_sha256": LAUNCH,
        "worker_reference_sha256": WORKER, "worker_diagnostic_sha256": digest(worker),
        "diagnostic_module_sha256": digest(module), "dataset_manifest_sha256": FROZEN,
        "seeded_triton_files": seeded, "diagnostic_input_tokens": 131072, "profile_device_id": profile_device,
    }
    (arm / "preflight.json").write_text(json.dumps(metadata, indent=2) + "\n")
    files.extend([worker.name, module.name])
    (arm / "SHA256SUMS").write_text("".join(f"{digest(arm / name)}  {name}\n" for name in sorted(files)))
    (arm / "preflight.exit").write_text("0\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "arm", "source", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("profile_device", type=int)
    args = parser.parse_args()
    print(json.dumps(prepare(args.control.resolve(strict=True), args.arm.resolve(),
                            args.source.resolve(strict=True), args.model.resolve(strict=True),
                            args.profile_device), indent=2))
