"""Reuse complete Triton cache entries from qualified same-image SGLang runs."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory

IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
OWNER_MODULE = "/sgl-workspace/sglang/python/fuseep_owner_counts.py"
ALLOCATOR_SUFFIX = "/site-packages/sgl_kernel_npu/mem_cache/allocator.py"
OWNER_KERNELS = ("_partial_counts", "_combine")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def launch(stage):
    raw = (stage / "launch.sh").read_bytes()
    args = shlex.split(raw.decode())
    if args[:2] != ["docker", "run"] or args.count(IMAGE) != 1:
        raise ValueError("Expected the pinned Ascend A3 image")
    runtime = (stage / "runtime").resolve(strict=True)
    task_source, = (args[i + 1].split(":", 1)[0] for i, token in enumerate(args[:-1])
                    if token in ("-v", "--volume") and args[i + 1].split(":")[1] == "/task")
    if Path(task_source).resolve(strict=True) != runtime:
        raise ValueError("The container task mount does not bind the staged runtime")
    cache, = (Path(x.partition("=")[2]) for x in args if x.startswith("TRITON_CACHE_DIR="))
    cache_on_disk = (runtime / cache.relative_to("/task")).resolve(strict=True)
    cache_on_disk.relative_to(runtime)
    helper = None
    if "SGLANG_NPU_FUSEEP_OWNER_COUNTS=1" in args:
        mounted, = (x.split(":", 1)[0] for x in args if x.endswith(f":{OWNER_MODULE}:ro"))
        helper = digest(Path(mounted).resolve(strict=True))
    return sha256(raw).hexdigest(), cache, cache_on_disk, helper


def qualified_groups(stage, names, target_mount):
    if (stage / "formal.exit").read_text().strip() != "0":
        raise ValueError("The source formal run did not qualify")
    launch_sha, cache_mount, cache, helper = launch(stage)
    if cache_mount != target_mount:
        raise ValueError("The source and target have different Triton cache paths")
    groups = {}
    for kernel in names:
        paths = sorted(cache.glob(f"*/__grp__{kernel}.json"))
        if not paths:
            raise ValueError(f"The qualified run did not retain {kernel}")
        for record in paths:
            group = record.parent
            paths_in_group = json.loads(record.read_bytes())["child_paths"]
            if not all(Path(name).name == name and Path(value) == cache_mount / group.name / name
                       for name, value in paths_in_group.items()):
                raise ValueError("Unexpected Triton cache group paths")
            members = (record.name, *sorted(paths_in_group))
            if any((group / name).is_symlink() or not (group / name).is_file() for name in members):
                raise ValueError("Missing or redirected cache group member")
            metadata = json.loads((group / f"{kernel}.json").read_bytes())
            target = metadata["target"]
            if metadata["name"] != kernel or (target["backend"], target["arch"]) != ("npu", "Ascend910_9382"):
                raise ValueError("Unexpected compiled kernel or target architecture")
            locations = (group / f"{kernel}.source").read_text().splitlines()[0]
            anchor = ALLOCATOR_SUFFIX if kernel == "alloc_extend_kernel" else OWNER_MODULE
            if anchor not in locations:
                raise ValueError("The retained cache group belongs to a different source kernel")
            hashes = {name: digest(group / name) for name in members}
            groups[group.name] = (group, hashes, kernel)
    return launch_sha, helper, groups


def seed(target, allocator_source, owner_source):
    if target in (allocator_source, owner_source):
        raise ValueError("The target already belongs to a qualified source run")
    with (target / "formal.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (target / "formal.phase").exists() or (target / "formal.exit").exists():
            raise ValueError("The target formal launcher has already started")
        name = (target / "name").read_text().strip()
        if subprocess.check_output(["docker", "ps", "-aq", "--filter", f"name=^/{name}$"]).strip():
            raise ValueError("The target container name is already in use")
        target_sha, target_mount, target_cache, target_helper = launch(target)
        alloc_sha, _, allocator_groups = qualified_groups(allocator_source, ("alloc_extend_kernel",), target_mount)
        owner_sha, owner_helper, owner_groups = qualified_groups(owner_source, OWNER_KERNELS, target_mount)
        if target_helper is None or target_helper != owner_helper:
            raise ValueError("The two launches pin different receiver-count sources")
        if allocator_groups.keys() & owner_groups.keys():
            raise ValueError("Duplicate cache keys across unrelated kernels")
        groups = {**allocator_groups, **owner_groups}
        for handle, (_, hashes, _) in groups.items():
            existing = target_cache / handle
            if existing.exists() and any(not (existing / k).is_file() or digest(existing / k) != v for k, v in hashes.items()):
                raise ValueError(f"Conflicting files for destination cache key {handle}")
        for handle, (source, hashes, _) in groups.items():
            existing = target_cache / handle
            if not existing.exists():
                with TemporaryDirectory(dir=target_cache) as tmp:
                    incoming = Path(tmp) / handle
                    incoming.mkdir()
                    for member, expected in hashes.items():
                        shutil.copy2(source / member, incoming / member)
                        if digest(incoming / member) != expected:
                            raise ValueError("The cache changed during staging")
                    incoming.rename(existing)
    return {"image": IMAGE, "target_launch_sha256": target_sha, "allocator_source_launch_sha256": alloc_sha,
            "owner_source_launch_sha256": owner_sha, "owner_helper_sha256": target_helper,
            "cache_groups": {key: {"kernel": kernel, "member_sha256": hashes}
                             for key, (_, hashes, kernel) in sorted(groups.items())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "allocator_source", "owner_source"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(seed(*(path.resolve(strict=True) for path in vars(args).values())), indent=2))
