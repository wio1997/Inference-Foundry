"""Build an isolated scoring runtime from the measured SGLang control."""

import argparse
import json
import os
from pathlib import Path
import shlex

from collect_sglang_standby_assets import files_for
from prepare_a3_tail_smoke_launch import digest, with_bounded_replay
from stage_sglang_two_donor_runtime import copy_verified, prepare_runtime_dirs


def import_files(source, argv):
    pythonpath, = [entry.partition("=")[2] for entry in argv if entry.startswith("PYTHONPATH=")]
    files = set()
    for entry in pythonpath.split(":"):
        path = Path(entry)
        if not path.is_relative_to("/task"):
            continue
        folder = source / path.relative_to("/task")
        if not folder.is_dir():
            continue
        folder.resolve(strict=True).relative_to(source)
        for file in folder.rglob("*"):
            if file.is_file() and file.suffix in (".py", ".so") and "__pycache__" not in file.parts:
                files.add(file.relative_to(source))
    return files


def prepare(base, stage, name):
    argv = shlex.split(base.read_text())
    base_mount, = [arg for flag, arg in zip(argv, argv[1:]) if flag == "-v" and arg.split(":")[1] == "/task"]
    source = Path(base_mount.split(":")[0]).resolve(strict=True)
    runtime = stage / "runtime"
    runtime.mkdir(exist_ok=False)
    expected = json.loads((source / "asset-plan.json").read_bytes())["files"]
    datasets = json.loads((source / "datasets/manifest.json").read_bytes())["profiles"]
    dataset_digests = {Path(entry["path"]).relative_to("/task"): entry["sha256"] for entry in datasets}
    source_digests = {}
    import_sources = import_files(source, argv)
    for relative in sorted(set(files_for(source, base)) | dataset_digests.keys() | import_sources):
        original, target = source / relative, runtime / relative
        if relative in dataset_digests:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(original, target)  # immutable benchmark input, verified by the scoring runner
        elif original.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            # The measured runtime can contain overlay files created after the
            # asset plan. Benchmark configs still use their original gate.
            measured = digest(original)
            if relative.parts[0] == "configs" and str(relative) in expected and measured != expected[str(relative)]:
                raise ValueError(f"The benchmark config differs from the retained plan: {relative}")
            copy_verified(original, target, measured)
            source_digests[str(relative)] = measured
    for i in range(1, len(argv)):
        if argv[i - 1] != "-v":
            continue
        host, _, target = argv[i].partition(":")
        path = Path(host)
        if path.is_relative_to(source):
            relocated = runtime / path.relative_to(source)
            if not relocated.exists():
                raise ValueError(f"Missing copied runtime mount: {relocated.relative_to(runtime)}")
            argv[i] = f"{relocated}:{target}"
    if any(str(source) in arg for arg in argv):
        raise ValueError("A formal launch still refers to the control's writable tree")
    prepare_runtime_dirs(argv, runtime)
    (runtime / "combined_qli_validation").mkdir(exist_ok=True)
    with_bounded_replay(argv, stage, name)
    launch = stage / "launch.sh"
    launch.write_text(shlex.join(argv) + "\n")
    model_mount, = [arg for flag, arg in zip(argv, argv[1:]) if flag == "-v" and arg.split(":")[1] == "/model"]
    model = Path(model_mount.split(":")[0]).resolve(strict=True)
    if model != Path(json.loads((runtime / "assets-state.json").read_bytes())["model"]).resolve(strict=True):
        raise ValueError("The benchmark model differs from the serving model")
    (stage / "model.path").write_text(f"{model}\n")
    manifest = stage / "source-manifest.json"
    manifest.write_text(json.dumps(source_digests, indent=2) + "\n")
    return {"baseline_launch_sha256": digest(base), "formal_launch_sha256": digest(launch),
            "input_manifest_sha256": digest(runtime / "datasets/manifest.json"),
            "measured_source_manifest_sha256": digest(manifest),
            "python_import_sources_preserved": len(import_sources),
            "new_runtime_has_no_audit_freeze_records": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    print(json.dumps(prepare(args.base, args.stage.resolve(), args.name), indent=2))
