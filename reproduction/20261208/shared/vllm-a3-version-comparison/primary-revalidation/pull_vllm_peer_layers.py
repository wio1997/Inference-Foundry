"""Copy the official comparison image from a scoped internal relay and verify every blob."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


MANIFEST = "49bbf712010a34848db69bfbdf4153c60b007711db76eb313bbe6555a5ccb97c"


def copy(endpoint, root):
    root.mkdir(parents=True, exist_ok=True)

    def download(name, num_bytes=None):
        target = root / name
        if not target.exists():
            pending = target.with_suffix(".receiving")
            subprocess.run(
                ["curl", "-fsS", "--noproxy", "*", "--connect-timeout", "10", "--max-time", "900",
                 "--retry", "2", endpoint.rstrip("/") + "/" + name, "-o", str(pending)],
                check=True,
            )
        else:
            pending = target
        if num_bytes is not None and pending.stat().st_size != num_bytes:
            raise ValueError("Layer size mismatch")
        digest = sha256()
        with pending.open("rb") as stream:
            for data in iter(lambda: stream.read(4 << 20), b""):
                digest.update(data)
        if digest.hexdigest() != name:
            raise ValueError("Layer digest mismatch")
        if pending != target:
            pending.replace(target)
        return target

    manifest = download(MANIFEST)
    bundled = json.loads(manifest.read_bytes())
    for layer in [bundled["config"], *bundled["layers"]]:
        path = download(layer["digest"].removeprefix("sha256:"), layer["size"])
        print(path.name, layer["size"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint")
    parser.add_argument("root", type=Path)
    copy(**vars(parser.parse_args()))
