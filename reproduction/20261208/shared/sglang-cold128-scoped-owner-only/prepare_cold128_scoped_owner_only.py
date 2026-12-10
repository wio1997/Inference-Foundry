"""Apply only the verified Target Verify MegaMoE scope to the selected cold 128K run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copy2
import subprocess

from prepare_target_verify_graph_mega_moe import GRAPH_ONLY, PROVIDER, TARGETS, patch_provider
from stage_fuseep_batch_validation_formal import immutable_inputs


CONTROL = "66611dfd1dc324c568cf9e4d42a9f4e3f35966136162d9e36a296a52460a819a"
DONOR = "1bb856db03dd45cdd103829e2204c8d46c365dc5dfafdcc85be8929014cae830"
QUALITY = "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a"
CONTROL_PROVIDER = "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30"
DONOR_FILES = {
    "fuseep_dsv41.py": "bef1dc75d2f41048e8a30e4d9c1240ac67b104fe6b7a6862404ed4d60cb09a88",
    "decode_cuda_graph_runner.py": "cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mounted(args, destination):
    refs = [(i, x.split(":")[0]) for i, x in enumerate(args[1:], 1)
            if args[i - 1] == "-v" and x.endswith(f":{destination}:ro")]
    return [(i, Path(path)) for i, path in refs]


def stage(control, donor, candidate):
    assert not any(candidate.iterdir())
    for root, expected in ((control, CONTROL), (donor, DONOR)):
        assert (root / "formal.exit").read_text().strip() == "0"
        assert digest(root / "launch.sh") == expected
        assert digest(root / "fixed-answer-131072.json") == QUALITY
    base = shlex.split((control / "launch.sh").read_text())
    verified = shlex.split((donor / "launch.sh").read_text())
    assert base.count(f"{PROVIDER}=0") == verified.count(f"{PROVIDER}=1") == verified.count(f"{GRAPH_ONLY}=1") == 1
    assert all(arg != f"{GRAPH_ONLY}=1" for arg in base)
    assert base.count("SGLANG_NPU_FUSEEP_OWNER_COUNTS=1") == verified.count("SGLANG_NPU_FUSEEP_OWNER_COUNTS=1") == 1

    mapping_flag = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (Path(x[len(mapping_flag):]).relative_to("/task") for x in base if x.startswith(mapping_flag))
    plan = json.loads((control / "runtime" / plan).read_text())
    files, seeds = immutable_inputs(control, candidate, base, Path(plan["output_dir"]).relative_to("/task"))
    args = list(base)
    for i in range(1, len(args)):
        if args[i - 1] != "-v":
            continue
        host, dest, *mode = args[i].split(":")
        path = Path(host)
        if path.is_relative_to(control):
            mapped = candidate / path.relative_to(control)
            if path.is_dir():
                mapped.mkdir(parents=True, exist_ok=True)
            mapped.resolve(strict=True).relative_to(candidate)
            args[i] = ":".join([str(mapped), dest, *mode])
    name = "task18-sglang-cold128-scoped-owner-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, item in enumerate(args) if item.startswith("task18.run="))
    args[label] = f"task18.run={name}"
    (candidate / "name").write_text(name + "\n")
    selected = candidate / "verify-moe-overlay"
    selected.mkdir()

    provider, runner = tuple(TARGETS)
    (provider_at, current), = mounted(args, TARGETS[provider])
    assert digest(current) == CONTROL_PROVIDER
    assert not mounted(args, TARGETS[runner])
    for key, expected in DONOR_FILES.items():
        (_, source), = mounted(verified, TARGETS[key])
        assert digest(source) == expected
        target = selected / key
        text = source.read_text()
        if key == provider:
            assert patch_provider(current.read_text()) == text
        compile(text, str(target), "exec")
        copy2(source, target)
    args[provider_at] = f"{selected / provider}:{TARGETS[provider]}:ro"
    args[args.index(f"{PROVIDER}=0")] = f"{PROVIDER}=1"
    at = args.index("--entrypoint")
    args[at:at] = ["-e", f"{GRAPH_ONLY}=1", "-v", f"{selected / runner}:{TARGETS[runner]}:ro"]
    assert args[-1] == base[-1]
    launcher = candidate / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    review_file = candidate / "launch-review.json"
    review = json.loads(review_file.read_bytes())
    review["formal_launch_sha256"] = digest(launcher)
    review_file.write_text(json.dumps(review, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for filename in ("name", launcher.name, review_file.name, *(f"verify-moe-overlay/{key}" for key in DONOR_FILES)):
        entries[filename] = digest(candidate / filename)
    manifest.write_text("".join(f"{entries[entry]}  {entry}\n" for entry in sorted(entries)))
    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--quiet", "--strict", manifest.name], cwd=candidate, check=True)
    return {
        "scope": "只在四提案的 Target Verify 小图打开已经验证的路由 MegaMoE。原 Engram、接收组计数与原服务参数保留。",
        "control_launch_sha256": CONTROL, "donor_launch_sha256": DONOR,
        "candidate_launch_sha256": digest(launcher), "provider_exact_patch_of_control": True,
        "frozen_input_files": files, "compiled_seed_files": seeds,
        "overlays": {name: {"container_path": TARGETS[name], "sha256": digest(selected / name)}
                     for name in DONOR_FILES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("control", "donor", "candidate"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(stage(*(path.resolve(strict=True) for path in vars(parser.parse_args()).values())),
                     ensure_ascii=False, indent=2))
