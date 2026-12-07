"""Compose the V3 profiling runtime from the qualified provider and mask capsule."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil

from stage_xllm_qli_v3_model import REFERENCE, integrate, replace_once


CAPSULE_MANIFEST = "ea6aa5006f6baa699885825794d5406358450d11328b2845c1ea0a73ddd9660f"
PROVIDER_MANIFEST = "8e3b81dafff83cbd7719244f98de306c0eb4a5fcd7f1fe470d335e56deb34f6e"
PROVIDER_BRIDGE = "9c697711601be21d5286ffcb103ab6d8d1648bc8091060f79f2c1fca69601fb0"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace_file(path, body):
    pending = path.with_suffix(path.suffix + ".next")
    with pending.open("x") as stream:
        stream.write(body)
    pending.replace(path)


def prepare(reference, provider, origin, capsule, stage):
    if reference == capsule or any(capsule.iterdir()):
        raise ValueError("Expected a fresh runtime directory")
    if digest(reference / "runtime.sha256") != CAPSULE_MANIFEST:
        raise ValueError("Unexpected reference runtime manifest")
    if digest(provider / "probe-package.sha256") != PROVIDER_MANIFEST:
        raise ValueError("Unexpected QLI V3 provider manifest")
    bridge = provider / "probe-bridge/qli_v3_probe.so"
    if digest(bridge) != PROVIDER_BRIDGE:
        raise ValueError("Unexpected QLI V3 bridge")

    shutil.copytree(reference, capsule, symlinks=True, copy_function=os.link, dirs_exist_ok=True)
    attention = capsule / "csa2_attention.py"
    replace_file(attention, integrate(attention.read_bytes()))
    provider_root = capsule / "qli-v3-install"
    shutil.copytree(provider / "qli-v3-install", provider_root, symlinks=True)
    native = capsule / "native-build-v3"
    native.mkdir()
    copied_bridge = native / bridge.name
    shutil.copyfile(bridge, copied_bridge)
    (native / "ascendc_opp").symlink_to("../qli-v3-install/packages/vendors")

    manifest = replace_once((reference / "runtime.sha256").read_text(), f"{REFERENCE}  {attention.name}",
                            f"{digest(attention)}  {attention.name}")
    for path in [*sorted(provider_root.rglob("*")), copied_bridge]:
        if path.is_file() and not path.is_symlink():
            manifest += f"{digest(path)}  {path.relative_to(capsule)}\n"
    replace_file(capsule / "runtime.sha256", manifest)

    runner = (origin / "run-grouped-profile.sh").read_text()
    binding = "XLLM_V41_NATIVE_ATTENTION_BINDING=$grouped_runtime/"
    runner = replace_once(runner, binding + "native-build/task18_xllm_v41_attention.so",
                          binding + "native-build-v3/qli_v3_probe.so")
    witness = "-e XLLM_V41_NATIVE_QLI_WITNESS=1"
    runner = replace_once(runner, witness, witness + "\n        -e XLLM_V41_NATIVE_QLI_V3=1")
    (stage / "run-grouped-profile.sh").write_text(runner)
    for filename in ("grouped-profile-launch.sh", "prepare_xllm_context.py", "collect_xllm_decode_profile.py"):
        shutil.copyfile(origin / filename, stage / filename)
    return sha256(manifest.encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for folder in ("reference", "provider", "origin", "capsule", "stage"):
        parser.add_argument(folder, type=Path)
    args = parser.parse_args()
    print(prepare(*(path.resolve(strict=True) for path in vars(args).values())))
