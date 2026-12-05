#!/usr/bin/env python3
"""Stage only Go proxy records identified by the pinned Mooncake etcd go.sum."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import shutil
from urllib.request import urlopen


GO_SUM = "00ff5254ce7dafe959ba41f5227e22cc599a9a293e003c4ccff9a9f9e1290beb"
PROXY = "https://proxy.golang.org/"


def records(lock):
    if hashlib.sha256(lock).hexdigest() != GO_SUM:
        raise ValueError("Expected the fixed Mooncake etcd go.sum")
    needed = set()
    for line in lock.decode().splitlines():
        module, version, _ = line.split()
        version, _, suffix = version.partition("/")
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", module) or ".." in module.split("/"):
            raise ValueError(f"Invalid module path: {module}")
        if not re.fullmatch(r"v[0-9][A-Za-z0-9.+-]+", version) or suffix not in ("", "go.mod"):
            raise ValueError(f"Invalid Go module version: {version}")
        escaped = re.sub(r"[A-Z]", lambda match: "!" + match[0].lower(), module)
        prefix = f"{escaped}/@v/{version}"
        needed.add(f"{prefix}.mod")
        if not suffix:
            needed.update((f"{prefix}.info", f"{prefix}.zip"))
    return sorted(needed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("go_sum", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    needed = records(args.go_sum.read_bytes())
    args.destination.mkdir(parents=True, exist_ok=True)

    def fetch(relative):
        target = args.destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".next")
        with urlopen(PROXY + relative, timeout=20) as source, partial.open("wb") as output:
            shutil.copyfileobj(source, output)
        partial.replace(target)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, needed))
    print(f"Staged {len(needed)} file proxy records")


if __name__ == "__main__":
    main()
