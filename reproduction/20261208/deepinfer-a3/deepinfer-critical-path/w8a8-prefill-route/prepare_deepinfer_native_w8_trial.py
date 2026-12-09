"""Prepare a private timed Prefill adapter candidate from the actual control arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from tempfile import TemporaryDirectory

LAUNCH_SHA = "303ddb697e5d7c78e78220ed11e13ce5073b3524af7bde0a17714b967a25a761"
MLP_SHA = "f9884f0ad5f717fc803426adbdd1f168f98e34c6a88b84741202526ca2a90efb"
BUFFER_SHA = "5f83710cd74807a1839d0174ac302a63478f32d5b1479ca0bdbe0cc7b12824e3"
MLP = Path("deepinfer/model_executor/models/v4_modules/mlp.py")
BUFFER = Path("deepinfer/model_executor/parallel_utils/userbuffer.py")
NATIVE = Path("deepinfer/ascend_910c/ops/moe_native_w8_prefill.py")
REUSE = (
    "attention_backend.py", "attention_prefill_packed.py", "packed-overlay.sha256",
    "probe_deepinfer_head32_quality.py", "run_xllm_aisbench.py", "seed_physical_ca.py",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(reference, destination, patch):
    if (digest(reference / "launch.sh"), digest(reference / "moe_candidate.py"),
        digest(reference / "packed-source" / BUFFER)) != (LAUNCH_SHA, MLP_SHA, BUFFER_SHA):
        raise ValueError("The reference arm does not match the verified runtime sources")
    if (reference / "packed-source" / NATIVE).exists():
        raise ValueError("The reference arm already contains a native adapter")
    destination.mkdir()
    copytree(reference / "packed-source", destination / "packed-source", symlinks=True)
    with TemporaryDirectory(dir=destination) as temp:
        checkout = Path(temp)
        for source, target in ((reference / "moe_candidate.py", MLP),
                               (reference / "packed-source" / BUFFER, BUFFER)):
            (checkout / target).parent.mkdir(parents=True, exist_ok=True)
            copy2(source, checkout / target)
        subprocess.run(["patch", "--batch", "-F0", "-p1", "-i", str(patch)],
                       cwd=checkout, check=True, capture_output=True)
        for source, target in ((MLP, Path("moe_candidate.py")), (BUFFER, Path("packed-source") / BUFFER),
                               (NATIVE, Path("packed-source") / NATIVE)):
            path = checkout / source
            compile(path.read_bytes(), str(source), "exec")
            output = destination / target
            if output.is_symlink() or not output.parent.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Patched source would escape the private runtime tree")
            copy2(path, output)

    for filename in REUSE:
        copy2(reference / filename, destination / filename)
    old = '    -e DEEPINFER_TASK18_YOCO_COMMUNITY_ALLTOALL=1\n'
    binding = old + "    -e DEEPINFER_NATIVE_W8A8_PREFILL=1\n"
    launcher = (reference / "launch.sh").read_text()
    check = '    sha256sum --check --quiet packed-overlay.sha256\n'
    archive = '  cp "$packed_overlay/packed-overlay.sha256" "$out/packed-overlay.sha256"\n'
    if any(launcher.count(anchor) != 1 for anchor in (old, check, archive)):
        raise ValueError("The standard packed Prefill launcher layout changed")
    launcher = launcher.replace(old, binding, 1)
    launcher = launcher.replace(check, check + "    sha256sum --check --strict --quiet native-w8-prefill.sha256\n", 1)
    launcher = launcher.replace(
        archive, archive + '  cp "$packed_overlay/native-w8-prefill.sha256" "$out/native-w8-prefill.sha256"\n', 1
    )
    start = destination / "launch.sh"
    start.write_text(launcher)
    subprocess.run(["bash", "-n", str(start)], check=True)
    record = json.loads((reference / "model-overlay.json").read_bytes())
    record.update(
        candidate_launcher_sha256=digest(start), rendered_moe_sha256=digest(destination / "moe_candidate.py"),
        native_w8_eager_prefill=True, native_w8_runtime_patch_sha256=digest(patch),
        native_w8_userbuffer_sha256=digest(destination / "packed-source" / BUFFER),
        native_w8_operator_module_sha256=digest(destination / "packed-source" / NATIVE),
    )
    output = destination / "model-overlay.json"
    output.write_text(json.dumps(record, indent=2) + "\n")
    (destination / "native-w8-prefill.sha256").write_text(
        "".join(f"{digest(destination / filename)}  {filename}\n" for filename in
                ("launch.sh", "moe_candidate.py", Path("packed-source") / BUFFER,
                 Path("packed-source") / NATIVE, "model-overlay.json"))
    )
    return {"reference_launcher": LAUNCH_SHA, "private_candidate_launcher": digest(start),
            "model_overlay": digest(output), "manifest": digest(destination / "native-w8-prefill.sha256")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "destination", "patch"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.reference.resolve(strict=True), args.destination.resolve(),
                             args.patch.resolve(strict=True)), indent=2))
