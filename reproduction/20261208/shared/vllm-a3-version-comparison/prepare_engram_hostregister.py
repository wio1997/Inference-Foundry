"""Keep the vLLM 0.34 launch and select its existing registered host-memory path."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess


MODEL_PIN = "9a432186dddb63b14659cc7d8b4be16db284458bbc5fd1655f18fe6f120cde53"
IMAGE = "sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30"
TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py"
SELECTOR = re.compile(r"(?m)^([ ]{20})local_vmm = \(\n"
                      r"(?:[ ]{24}[^\n]+\n){6}[ ]{20}\)")
CACHE = "foundry-runs/spec4/runtime/vllm_native134/cache/triton"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(arm, winning_arm, original_model):
    source = original_model.read_bytes()
    assert sha256(source).hexdigest() == MODEL_PIN
    source = source.decode()
    selected, = SELECTOR.finditer(source)
    assert "HardwareCapability.ENGRAM_LOCAL_HOST_VMM" in selected[0]
    modified = source[:selected.start()] + selected[1] + "local_vmm = False" + source[selected.end():]
    assert modified[:selected.start()] == source[:selected.start()]
    model = arm / "model-hostregister.py"
    model.write_text(modified)
    subprocess.run([
        "docker", "run", "--rm", "--runtime", "runc", "--network", "none",
        "--cpus", "1", "--memory", "160m", "--entrypoint", "python3",
        "-v", f"{model}:/test/model.py:ro", IMAGE,
        "-c", "compile(open('/test/model.py','rb').read(), '/test/model.py', 'exec')",
    ], check=True)

    launch = arm / "launch-four-proposals.sh"
    argv = shlex.split(launch.read_text())
    winning = shlex.split((winning_arm / launch.name).read_text())
    assert argv[-1] == winning[-1] and argv.count(IMAGE) == winning.count(IMAGE) == 1
    assert not any(TARGET in arg for arg in argv)
    offset = argv.index(IMAGE)
    argv[offset:offset] = ["-v", f"{model}:{TARGET}:ro"]
    launch.write_text(shlex.join(argv) + "\n")
    subprocess.run(["bash", "-n", str(launch)], check=True)
    runner = arm / "run_vllm_four_proposals.sh"
    text = runner.read_text()
    anchor = ' --benchmark-lock "$benchmark_lock" --execute'
    assert text.count(anchor) == 1 and "--profiles" not in text
    runner.write_text(text.replace(anchor, ' --benchmark-lock "$benchmark_lock" --profiles 262144 --execute'))
    subprocess.run(["bash", "-n", str(runner)], check=True)

    seed = winning_arm / CACHE
    assert not any(path.is_symlink() for path in seed.rglob("*"))
    shutil.copytree(seed, arm / CACHE, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.lock", "*.tmp"))
    seed_files = [p for p in (arm / CACHE).rglob("*") if p.is_file()]
    assert seed_files
    preflight = arm / "preflight.json"
    data = json.loads(preflight.read_bytes())
    data["candidate_launch_sha256"] = digest(launch)
    data["engram_mode"] = "registered_host_memory"
    preflight.write_text(json.dumps(data, indent=2) + "\n")
    manifest = arm / "SHA256SUMS"
    files = [line.split(maxsplit=1)[1] for line in manifest.read_text().splitlines()]
    files.append(model.name)
    manifest.write_text("".join(f"{digest(arm / path)}  {path}\n" for path in sorted(files)))
    return {"actual_launch_sha256": digest(launch), "reference_model_sha256": MODEL_PIN,
            "candidate_model_sha256": digest(model), "only_model_change": "local_vmm=False",
            "existing_registered_host_memory_fallback": True, "triton_cache_seed_files": len(seed_files),
            "official_image": IMAGE}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arm", "winning_arm", "original_model"):
        parser.add_argument(name, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
