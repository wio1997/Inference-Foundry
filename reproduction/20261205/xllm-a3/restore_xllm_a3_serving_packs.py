"""Restore exact serving submodule commits into a private xLLM A3 checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile


def git(repo, *argv, stdin=None):
    return subprocess.check_output(["git", "-C", str(repo), *argv], stdin=stdin)


def text(repo, *argv):
    return git(repo, *argv).decode().strip()


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("archive", type=Path)
parser.add_argument("sha256")
args = parser.parse_args()
source = args.source.resolve()
archive = args.archive.resolve()
assert digest(archive) == args.sha256, "Serving module archive hash mismatch"
pack_dir = archive.parent / "serving-packs"
pack_dir.mkdir(exist_ok=True)
completed = {}
with tarfile.open(archive, "r") as bundle:
    manifest = json.load(bundle.extractfile("serving-modules.json"))
    assert manifest["root_commit"] == text(source, "rev-parse", "HEAD")
    for item in manifest["modules"]:
        relative, commit, tree = item["path"], item["commit"], item["tree"]
        path = Path(relative)
        assert not path.is_absolute() and ".." not in path.parts and relative not in completed
        assert re.fullmatch(r"[0-9a-f]{40}", commit) and re.fullmatch(r"[0-9a-f]{40}", tree)
        parents = [parent for parent in completed if relative.startswith(parent + "/")]
        root = source / max(parents, key=len) if parents else source
        member = (source / path).relative_to(root)
        mode, kind, expected, *_ = text(root, "ls-tree", "HEAD", str(member)).split()
        assert (mode, kind, expected) == ("160000", "commit", commit), relative
        git(root, "submodule", "init", "--", str(member))
        repo = source / path
        assert repo.resolve() == repo

        name = item["pack"]
        assert re.fullmatch(r"module-\d{2}\.pack", name)
        pack = pack_dir / name
        with bundle.extractfile(name) as stream, pack.open("wb") as output:
            shutil.copyfileobj(stream, output)
        assert pack.stat().st_size == item["bytes"] and digest(pack) == item["sha256"], relative

        repo.mkdir(parents=True, exist_ok=True)
        if not (repo / ".git").exists():
            git(repo, "init", "-q")
        assert Path(text(repo, "rev-parse", "--show-toplevel")).resolve() == repo
        assert not text(repo, "status", "--porcelain", "--ignore-submodules=all"), relative
        shallow = repo / text(repo, "rev-parse", "--git-path", "shallow")
        old = shallow.read_text().splitlines() if shallow.exists() else []
        if commit not in old:
            pending = shallow.with_suffix(".next")
            pending.write_text("\n".join([*old, commit]) + "\n")
            pending.replace(shallow)
        with pack.open("rb") as stream:
            git(repo, "index-pack", "--stdin", "--strict", stdin=stream)
        assert text(repo, "rev-parse", f"{commit}^{{tree}}") == tree, relative
        git(repo, "checkout", "-q", "--detach", commit)
        git(repo, "fsck", "--connectivity-only", "--no-dangling", "--no-reflogs", commit)
        git(root, "submodule", "absorbgitdirs", "--", str(member))
        assert text(repo, "rev-parse", "HEAD") == commit, relative
        completed[relative] = commit
        print(f"Verified serving module {relative} {commit}", flush=True)

for line in git(source, "submodule", "status", "--recursive").decode().splitlines():
    state = line[0]
    commit, relative, *_ = line[1:].split()
    if not relative.startswith("xllm-kernel/third_party/catlass/"):
        assert state == " " and completed.get(relative) == commit, relative
receipt = archive.parent / "serving-packs-ready.json"
pending = receipt.with_suffix(".next")
pending.write_text(json.dumps(completed, indent=2) + "\n")
pending.replace(receipt)
