#!/usr/bin/env python3
"""Rebuild the exact PR source tree using an existing checkout and a Git blob delta."""

import argparse
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path, PurePosixPath


BASE = "2437a395e2840fe7bed127babf34f5817d3fe5d6"
HEAD = "583d5e69182c2958107360246f6301bc94045c0d"
TREE = "874c35959cdcfbf8c838a9739dd833414cf5948b"


def git(repo, *args, payload=None):
    return subprocess.run(
        ["git", "-C", str(repo), *args], input=payload, stdout=subprocess.PIPE, check=True
    ).stdout


def tree_entries(repo, revision):
    entries = {}
    for entry in git(repo, "ls-tree", "-rz", revision).split(b"\0"):
        if entry:
            properties, path = entry.split(b"\t", 1)
            mode, _, digest = properties.decode().split()
            entries[path.decode()] = {"mode": mode, "sha": digest}
    return entries


def restore_submodules(seed, checkout, revision, prefix=""):
    pins = {}
    for name, location in tree_entries(checkout, revision).items():
        if location["mode"] != "160000":
            continue
        original, target = seed / name, checkout / name
        pin = location["sha"]
        full_name = prefix + name
        if not (original / ".git").exists():
            if not prefix:
                raise ValueError(f"Missing required submodule seed {name}")
            pins[full_name] = {"revision": pin, "materialized": False}
            continue
        git(original, "cat-file", "-e", f"{pin}^{{commit}}")
        git(checkout, "clone", "--quiet", "--shared", "--no-checkout", "--", str(original), str(target))
        git(target, "checkout", "--quiet", "--detach", pin)
        pins[full_name] = {"revision": pin, "materialized": True}
        pins.update(restore_submodules(original, target, pin, full_name + "/"))
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    seed, inputs, checkout = (path.resolve() for path in (args.seed, args.inputs, args.checkout))
    os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"
    if checkout.exists() or git(seed, "rev-parse", "HEAD").decode().strip() != BASE:
        raise ValueError("Expected a fresh destination and the pinned image source seed")
    delta = json.loads((inputs / "source-delta.json").read_text())
    if (delta["base"], delta["head"]) != (BASE, HEAD):
        raise ValueError("Unexpected delta revisions")
    commit = (inputs / "upstream.commit").read_bytes()
    if git(seed, "hash-object", "-t", "commit", "--stdin", payload=commit).decode().strip() != HEAD:
        raise ValueError("Unexpected raw PR commit")

    git(seed, "clone", "--quiet", "--shared", "--no-checkout", "--", str(seed), str(checkout))
    git(checkout, "read-tree", BASE)
    before = tree_entries(checkout, BASE)
    expected_files = {name for name, change in delta["changes"].items() if change["after"]}
    index_updates = io.BytesIO()
    with tarfile.open(inputs / "source-delta.tar.gz", "r:gz") as bundle:
        files = {}
        for member in bundle:
            if member.name in files or member.name not in expected_files or not member.isfile():
                raise ValueError(f"Unexpected delta member {member.name}")
            files[member.name] = member
        if files.keys() != expected_files:
            raise ValueError("Delta archive is missing files")
        for name, change in delta["changes"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or ".git" in relative.parts:
                raise ValueError(f"Invalid Git path {name}")
            if before.get(name) != change["before"]:
                raise ValueError(f"Unexpected original Git entry {name}")
            replacement = change["after"]
            if replacement:
                content = bundle.extractfile(files[name]).read()
                blob = git(checkout, "hash-object", "-w", "--stdin", payload=content).decode().strip()
                mode = replacement["mode"]
                if blob != replacement["sha"] or mode not in {"100644", "100755"}:
                    raise ValueError(f"Unexpected replacement Git entry {name}")
            else:
                mode, blob = "0", "0" * 40
            index_updates.write(f"{mode} {blob}\t{name}\0".encode())
    git(checkout, "update-index", "-z", "--index-info", payload=index_updates.getvalue())
    tree = git(checkout, "write-tree").decode().strip()
    if tree != TREE or commit.splitlines()[0] != f"tree {TREE}".encode():
        raise ValueError(f"Reconstructed tree {tree} differs from the PR tree")
    git(checkout, "hash-object", "-t", "commit", "-w", "--stdin", payload=commit)
    with (checkout / ".git/shallow").open("a") as shallow:
        shallow.write(f"{HEAD}\n")
    git(checkout, "checkout", "--quiet", "--detach", "--force", HEAD)
    git(checkout, "reset", "--hard", HEAD)
    pins = restore_submodules(seed, checkout, HEAD)
    if git(checkout, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Rebuilt source has tracked modifications")
    print(json.dumps({"revision": HEAD, "tree": tree, "submodules": pins}, indent=2))


if __name__ == "__main__":
    main()
