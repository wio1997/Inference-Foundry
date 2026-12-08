"""Relocate a checked DeepInfer runtime and prepare the fixed-answer entry point."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def destination(work, value):
    _, separator, relative = value.partition("/deepinfer-pr285/")
    if not separator:
        raise ValueError("Runtime pointer does not select a DeepInfer artifact")
    actual = (work / relative).resolve(strict=True)
    actual.relative_to(work)
    return actual


def restore_pointer(work, marker):
    path = destination(work, marker.read_text().strip())
    marker.write_text(f"{path}\n")
    return path


def restore_manifest(work, manifest):
    entries = [row.split("  ", 1) for row in manifest.read_text().splitlines()]
    restored = []
    for expected, old_path in entries:
        path = destination(work, old_path)
        if digest(path) != expected:
            raise ValueError(f"Unexpected relocated provider or model asset: {path.name}")
        restored.append(f"{expected}  {path}\n")
    manifest.write_text("".join(restored))


def prepare(root, overlay):
    work = root / "deepinfer-pr285"
    host = restore_pointer(work, work / "host-runtime-moe-layout-ready.txt")
    flash = restore_pointer(work, work / "flashmla-runtime-ready.txt")
    dependencies = restore_pointer(work, work / "python-deps-ready.txt")
    provider = restore_pointer(work, root / "log/active-deepinfer-pr285-provider-binding-build.txt")
    for path in (host / "cpu-import.json", flash / "flash_mla/flash_mla_interface.py",
                 dependencies / "tile_kernels/__init__.py", provider / "provider-abi-registration.json"):
        if not path.is_file():
            raise ValueError(f"Required runtime receipt is missing: {path.name}")
    restore_manifest(work, provider / "operator-archives.sha256")
    restore_manifest(work, host / "moe-layout.sha256")

    launcher = overlay / "run_deepinfer_pr285_single.sh"
    if digest(launcher) != "aefc16e6849bb99a4139e34a0a5cfedcc16324ab34805e38ec7ead42ae676c17":
        raise ValueError("The base quality launcher differs from the retained recipe")
    if digest(overlay / "attention_prefill_packed.py") != "5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2":
        raise ValueError("The packed schedule differs from the measured candidate")
    probe = overlay / "probe_deepinfer_head32_quality.py"
    if not probe.is_file():
        raise ValueError("The fixed-answer client must be prepared before starting the service")
    code = launcher.read_text()
    # The untouched host tree lacks attention_prefill_packed.py. A nested
    # file mount would require creating its target inside a read-only mount.
    packed_source = overlay / "packed-source"
    shutil.copytree(host / "source", packed_source, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    files = {"attention_backend.py": "deepinfer/model_executor/layers/attention_backend.py",
             "attention_prefill_packed.py": "deepinfer/ascend_910c/ops/attention_prefill_packed.py"}
    for file, relative in files.items():
        target = packed_source / relative
        if target.is_symlink():
            raise ValueError(f"Packed source has a symlink at {relative}")
        shutil.copyfile(overlay / file, target)
    nested_mounts = ('    -v "$packed_overlay/attention_backend.py:/deepinfer-source/$packed_backend:ro"\n'
                     '    -v "$packed_overlay/attention_prefill_packed.py:/deepinfer-source/$packed_ops:ro"\n')
    root_mount = '-v "$host_runtime/source:/deepinfer-source:ro"'
    if code.count(nested_mounts) != 1 or code.count(root_mount) != 1:
        raise ValueError("Expected the retained base and nested packed-source mounts")
    code = code.replace(nested_mounts, "").replace(root_mount, '-v "$packed_overlay/packed-source:/deepinfer-source:ro"')
    anchor = '  docker exec -i "$name" python3 - "${prefill_variant:-stock}" < "$launcher_dir/probe_deepinfer_head32_quality.py"'
    if code.count(anchor) != 1:
        raise ValueError("The retained fixed-answer command is ambiguous")
    command = ('  docker exec -i -e no_proxy=127.0.0.1,localhost "$name" python3 -B - packed-swa-metadata'
               ' --input-tokens 131072 --url http://127.0.0.1:18538/v1/completions'
               ' < "$launcher_dir/probe_deepinfer_head32_quality.py"')
    with (overlay / "run_relocated_quality.sh").open("x") as stream:
        stream.write(code.replace(anchor, command))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    prepare(args.root.resolve(strict=True), args.overlay.resolve(strict=True))
