"""Package the pinned Git objects used by the xLLM A3 serving build."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tarfile


def git(repo, *argv):
    return subprocess.check_output(["git", "-C", str(repo), *argv])


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
source = args.source.resolve()
destination = args.destination.resolve()
destination.mkdir(parents=True, exist_ok=True)

revision = git(source, "rev-parse", "HEAD").decode().strip()
assert revision == "2437a395e2840fe7bed127babf34f5817d3fe5d6"
if (destination / "serving-modules.tar").exists():
    parser.error("The selected destination already has a serving module archive")
modules = []
for line in git(source, "submodule", "status", "--recursive").decode().splitlines():
    state = line[0]
    commit, relative, *_ = line[1:].split()
    if relative.startswith("xllm-kernel/third_party/catlass/"):
        continue
    if state != " ":
        raise RuntimeError(f"Serving dependency is not pinned: {relative}")
    repo = source / relative
    tree = git(repo, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    items = git(repo, "ls-tree", "-rtz", commit).split(b"\0")
    objects = {commit, tree}
    for entry in filter(None, items):
        mode, kind, object_id = entry.split(b"\t", 1)[0].split()
        if mode != b"160000":
            assert kind in (b"tree", b"blob")
            objects.add(object_id.decode())
    filename = f"module-{len(modules):02d}.pack"
    path = destination / filename
    with path.open("wb") as stream:
        subprocess.run(
            ["git", "-C", str(repo), "pack-objects", "--stdout", "--compression=1"],
            input=("\n".join(sorted(objects)) + "\n").encode(), stdout=stream, check=True,
        )
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    modules.append({"path": relative, "commit": commit, "tree": tree, "pack": filename,
                    "sha256": digest, "bytes": path.stat().st_size})
    print(f"Packed {relative} {commit} {path.stat().st_size} bytes", flush=True)

manifest = destination / "serving-modules.json"
manifest.write_text(json.dumps({"root_commit": revision, "modules": modules}, indent=2) + "\n")
archive = destination / "serving-modules.tar"
with tarfile.open(archive, "w") as output:
    output.add(manifest, arcname=manifest.name)
    for module in modules:
        output.add(destination / module["pack"], arcname=module["pack"])
with archive.open("rb") as stream:
    print(f"Archive SHA-256 {file_digest(stream, 'sha256').hexdigest()}")
