"""Restage the measured two-donor SGLang runtime for a single-provider comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil

from collect_sglang_standby_assets import native_files_for
from stage_sglang_two_donor_runtime import restage_fusion


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, accepted, probe_stage, task_stage):
    container_library = "SGLANG_DSV41_FUSED_MOE_OPAPI="
    baseline = json.loads((source / "fusion-launch-argv.json").read_bytes())
    native = native_files_for(source, baseline)
    tested = json.loads((probe_stage / "verified-package-pair.json").read_bytes())["packages"]
    provider_file, = (
        Path(arg.removeprefix(container_library)) for arg in baseline if arg.startswith(container_library)
    )
    if not provider_file.is_relative_to("/task") or provider_file.name != "libcust_opapi.so":
        raise ValueError("Unexpected provider location in the measured launch")
    provider_mount = provider_file.parents[2]
    normalized = []
    outputs = {}
    for split in (22, 5):
        arm = task_stage / f"split-{split}"
        arm.mkdir()
        runtime = restage_fusion(source, accepted, arm)
        for relative in sorted(native):
            dest = runtime / relative
            if not dest.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / relative, dest)
            if digest(dest) != digest(source / relative):
                raise ValueError(f"The staged native asset changed: {relative}")
        provider = Path((probe_stage / f"provider-{split}.path").read_text().strip()).resolve(strict=True)
        if not provider.is_relative_to(probe_stage / f"provider-{split}"):
            raise ValueError("Provider path leaves the verified device experiment")
        library = provider / "op_api/lib/libcust_opapi.so"
        if not library.is_file() or not (runtime / provider_mount.relative_to("/task")).is_dir():
            raise FileNotFoundError("Provider bind mount inputs")
        names = tested[str(split)]["image_kernel_digests"]
        for name, expected in names.items():
            obj, = provider.rglob(name)
            if digest(obj) != expected:
                raise ValueError(f"Unexpected provider kernel bytes for {name}")
        args = json.loads((runtime / "fusion-launch-argv.json").read_bytes())
        if "SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH=1" not in args or "SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=1" not in args:
            raise ValueError("The two-donor settings were lost")
        if any(arg.endswith(f":{provider_mount}:ro") for arg in args):
            raise ValueError("The measured command already overrides the provider directory")
        name = f"task18-sglang-fuseep-{task_stage.name.rsplit('.', 1)[-1]}-split-{split}"
        args[args.index("--name") + 1] = name
        mounted = f"{provider}:{provider_mount}:ro"
        entry = args.index("--entrypoint")
        args[entry:entry] = ["-v", mounted]
        args[2:2] = ["--label", "task=TASK-18", "--label", f"task18.run={name}"]
        normalized.append([
            arg.replace(str(provider), "<PROVIDER>").replace(str(runtime), "<RUNTIME>").replace(name, "<CONTAINER>")
            for arg in args
        ])
        launch = arm / "launch.sh"
        launch.write_text(shlex.join(args) + "\n")
        (arm / "runtime.path").write_text(str(runtime) + "\n")
        (arm / "name").write_text(name + "\n")
        outputs[str(split)] = {
            "launch_sha256": digest(launch), "provider_library_sha256": digest(library),
            "provider_container_library": str(provider_file), "provider_package_sha256": tested[str(split)]["package_sha256"],
        }
    if normalized[0] != normalized[1]:
        raise ValueError("The arms differ beyond the provider, name and runtime path")
    return {"accepted_reference_sha256": digest(accepted), "matched_launch_except_provider": True,
            "model": json.loads((source / "assets-state.json").read_bytes())["model"],
            "native_assets_unchanged": len(native), "variants": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "accepted", "probe_stage", "task_stage"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = prepare(*(path.resolve(strict=True) for path in (args.source, args.accepted, args.probe_stage, args.task_stage)))
    print(json.dumps(result, indent=2))
