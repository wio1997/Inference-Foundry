#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Latest A3 image staging directory is required}")
mode=${2:-verify}
[[ "$mode" == verify || "$mode" == import ]]
cd -- "$stage"
exec {stage_fd}>image-verification.lock
flock -n "$stage_fd"

manifest=44f3ca5ed6fddc5c970b4866179095dd646ab4fe875fe4935696ea3c6a7f2f22
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
tag=task18-xllm-a3-current:44f3ca5ed6fd
python3 - "$manifest" "$image" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

manifest, image = sys.argv[1:]
dest = Path("dir")
raw = Path("manifest.pinned.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == manifest
metadata = json.loads(raw)
assert metadata["config"]["digest"] == image
descriptors = [metadata["config"], *metadata["layers"]]
missing = [
    descriptor["digest"] for descriptor in descriptors
    if not (dest / descriptor["digest"].removeprefix("sha256:")).is_file()
]
if missing:
    print("Waiting for verified blobs " + ", ".join(missing), file=sys.stderr)
    sys.exit(75)
for descriptor in descriptors:
    key = descriptor["digest"].removeprefix("sha256:")
    blob = dest / key
    assert blob.stat().st_size == descriptor["size"], key
    checksum = hashlib.sha256()
    with blob.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    assert checksum.hexdigest() == key, key

cfg = json.loads((dest / image.removeprefix("sha256:")).read_bytes())
assert cfg["os"] == "linux" and cfg["architecture"] == "arm64"
assert "CANN_VERSION=9.3.0" in cfg["config"]["Env"]
assert cfg["config"]["Labels"]["org.opencontainers.image.revision"] == "2437a395e2840fe7bed127babf34f5817d3fe5d6"
(dest / "version").write_bytes(b"Directory Transport Version: 1.1\n")
pending = dest / "manifest.json.next"
pending.write_bytes(raw)
pending.replace(dest / "manifest.json")
receipt = Path("image-verified.json.next")
receipt.write_text(json.dumps({"manifest_digest": "sha256:" + manifest, "config_digest": image,
                               "verified_descriptors": len(descriptors), "platform": "linux/arm64"}) + "\n")
receipt.replace("image-verified.json")
PY

[[ "$mode" == import ]] || exit 0
if ! docker image inspect "$image" >/dev/null 2>&1; then
  ionice -c 3 nice -n 15 skopeo copy "dir:$stage/dir" "docker-daemon:$tag"
fi
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
timeout --kill-after=10 90 docker run --rm -i --runtime=runc --network=none --cpus=1 --memory=1200m \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 --entrypoint python3 "$image" - \
  >image-cpu-preflight.json.next <<'PY'
import importlib.metadata
import json
import os
import platform
import torch

assert platform.machine() == "aarch64"
assert os.environ.get("CANN_VERSION") == "9.3.0"
assert (torch.tensor(2) + 3).item() == 5
packages = {}
for name in ("torch", "torch-npu", "flash-linear-attention-npu-a3", "triton-ascend"):
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        packages[name] = None
print(json.dumps({"architecture": platform.machine(), "cann": os.environ["CANN_VERSION"],
                  "packages": packages, "cpu_tensor_check": "passed"}))
PY
mv -f image-cpu-preflight.json.next image-cpu-preflight.json
printf '%s\n' "$image" >image-ready.txt.next
mv -f image-ready.txt.next image-ready.txt
