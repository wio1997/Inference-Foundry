"""Stream the verified ARM64 OCI image in the Docker load archive format."""

import io
import json
from pathlib import Path
import sys
import tarfile


def write(root, stream):
    image = json.loads((root / "manifest.json").read_bytes())
    config = root / image["config"]["digest"].removeprefix("sha256:")
    layers = []
    with tarfile.open(fileobj=stream, mode="w|") as output:
        output.add(config, arcname="config.json", recursive=False)
        for index, layer in enumerate(image["layers"]):
            name = f"layer-{index:02d}.tar.gz"
            output.add(root / layer["digest"].removeprefix("sha256:"), arcname=name, recursive=False)
            layers.append(name)
        data = json.dumps([{"Config": "config.json", "Layers": layers,
                            "RepoTags": ["task18-vllm-reference:0.34.0rc1-a3"]}]).encode()
        header = tarfile.TarInfo("manifest.json")
        header.size = len(data)
        output.addfile(header, io.BytesIO(data))


if __name__ == "__main__":
    write(Path(sys.argv[1]), sys.stdout.buffer)
