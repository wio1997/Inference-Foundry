"""Reuse matching cold-64K allocator products from the two CANN 9.3 arms."""

from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import sys


CACHE = Path("cann93-output/triton_cache_dir")


def group_files(artifact_names):
    names = {Path(name) for name in artifact_names}
    groups = {n for n in names if n.name == "__grp__alloc_extend_kernel.json"}
    assert groups and all(n.is_relative_to(CACHE) and ".." not in n.parts for n in names)
    assert all(any(n.parent == g.parent for g in groups) and "alloc_extend_kernel" in n.name for n in names)
    return names, groups


def same_image_cold64(stage, mode):
    spec = json.loads((stage / "launch-review.json").read_bytes())
    assert spec["mode"] == mode and spec["formal_profile"] == 65536
    return spec["image"]


def main():
    routed, shared, routed_activity, shared_activity, seed = [Path(x).resolve() for x in sys.argv[1:]]
    image = same_image_cold64(routed, "native-routed")
    assert same_image_cold64(shared, "native-shared") == image
    a, b = [json.loads(path.read_bytes()) for path in (routed_activity, shared_activity)]
    assert a["new_files"] and set(a["new_files"]) == set(b["new_files"])
    assert not any(d[k] for d in (a, b) for k in ("removed_files", "modified_files"))
    files, groups = group_files(a["new_files"])
    for group in groups:
        spec = json.loads((routed / "runtime" / group).read_bytes())
        children = spec["child_paths"]
        assert {group.parent / n for n in children} == {n for n in files if n.parent == group.parent and n != group}
        assert all(Path(name).name == name and PurePosixPath(location) == PurePosixPath("/") / group.parent / name
                   for name, location in children.items())
    checksums = {}
    for n in sorted(files):
        src, other = [stage / "runtime" / n for stage in (routed, shared)]
        assert not src.is_symlink() and not other.is_symlink() and src.is_file() and other.is_file()
        original = src.read_bytes()
        assert original == other.read_bytes()
        checksums[str(n)] = sha256(original).hexdigest()
    seed.mkdir(exist_ok=False)
    for n in sorted(files):
        dst = seed / n
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(routed / "runtime" / n, dst)
        assert sha256(dst.read_bytes()).hexdigest() == checksums[str(n)]
    manifest = {"image": image, "input_tokens": 65536, "allocator_files": checksums,
                "compiler_activity_sha256": [sha256(p.read_bytes()).hexdigest() for p in (routed_activity, shared_activity)]}
    (seed / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
