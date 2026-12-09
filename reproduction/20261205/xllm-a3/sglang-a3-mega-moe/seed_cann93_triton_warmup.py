"""Seal common cold-warmup Triton files and install them for the same CANN 9.3 image."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil


CACHE = Path("cann93-output/triton_cache_dir")


def read(path):
    return json.loads(path.read_bytes())


def checked_files(runtime, files):
    cache = (runtime / CACHE).resolve(strict=True)
    data = {}
    for name in files:
        rel = Path(name)
        if not rel.is_relative_to(CACHE) or ".." in rel.parts:
            raise ValueError(f"Unexpected cache location: {name}")
        path = runtime / rel
        path.resolve(strict=True).relative_to(cache)
        if path.is_symlink():
            raise ValueError(f"Unexpected Triton file symlink: {path.name}")
        data[name] = sha256(path.read_bytes()).hexdigest()
    return data


def check_groups(runtime, files):
    groups = {Path(name) for name in files if Path(name).name.startswith("__grp__")}
    if not groups or {Path(name).parent for name in files} != {g.parent for g in groups}:
        raise ValueError("Triton files must form complete cache groups")
    for group in groups:
        children = read(runtime / group)["child_paths"]
        expected = {str(group.parent / name) for name in children}
        actual = {name for name in files if Path(name).parent == group.parent and name != str(group)}
        if expected != actual or any(Path(name).name != name or
                                     PurePosixPath(path) != PurePosixPath("/") / group.parent / name
                                     for name, path in children.items()):
            raise ValueError(f"Inconsistent Triton cache group: {group.name}")


def capture(seed, arm_pairs):
    if len(arm_pairs) < 4:
        raise ValueError("Supply the accepted 32K and 64K routed/shared stages")
    image = None
    profiles, scopes = set(), set()
    control = None
    logs = []
    for stage_name, log_name in arm_pairs:
        stage, log = [Path(p).resolve(strict=True) for p in (stage_name, log_name)]
        log.relative_to(stage / "runtime/results/sglang")
        review = read(stage / "launch-review.json")
        if (stage / "smoke.exit").read_text().strip() != "0":
            raise ValueError("Expected an accepted model run")
        image = image or review["image"]
        if review["image"] != image:
            raise ValueError("Cache sources use different images")
        profile, mode = review["formal_profile"], review["mode"]
        if log.parent.name != f"warmup_{profile}_try1":
            raise ValueError("Expected the retained first cold warmup")
        scopes.add((profile, mode))
        profiles.add(profile)
        activity = read(log)
        if activity["removed_files"] or activity["modified_files"]:
            raise ValueError("Expected newly generated warmup files only")
        digest = checked_files(stage / "runtime", activity["new_files"])
        check_groups(stage / "runtime", digest)
        if control is None:
            control = digest
            source = stage / "runtime"
        if digest != control:
            raise ValueError("Warmup cache sources differ")
        logs.append(sha256(log.read_bytes()).hexdigest())
    if scopes != {(length, mode) for length in (32768, 65536) for mode in ("native-routed", "native-shared")}:
        raise ValueError("Both modes at 32K and 64K must match")
    seed.mkdir(exist_ok=False)
    copy_files(source, seed, control)
    manifest = {"image": image, "input_tokens": sorted(profiles), "cache_files": control,
                "compiler_activity_sha256": logs}
    (seed / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def copy_files(source, target, digest):
    for name in digest:
        dest = target / name
        if dest.exists():
            raise ValueError(f"Expected an empty launch cache: {dest.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, dest)
    if checked_files(target, digest) != digest:
        raise ValueError("Installed Triton files differ from the sealed seed")


def install(seed, target, image, profile):
    spec = read(seed / "manifest.json")
    if image != spec["image"] or profile not in spec["input_tokens"]:
        raise ValueError("The Triton seed does not cover this image and profile")
    digest = spec["cache_files"]
    if checked_files(seed, digest) != digest:
        raise ValueError("Triton input seed failed integrity check")
    check_groups(seed, digest)
    copy_files(seed, target, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser("capture")
    snapshot.add_argument("--arm", action="append", nargs=2, required=True, metavar=("STAGE", "WARMUP_ACTIVITY"))
    restore = commands.add_parser("install")
    restore.add_argument("runtime", type=Path)
    restore.add_argument("image")
    restore.add_argument("profile", type=int)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.seed, args.arm)
    else:
        install(args.seed, args.runtime, args.image, args.profile)
