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
if [[ "$mode" == verify || ! -s image-verified.json ]]; then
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
fi

[[ "$mode" == import ]] || exit 0
printf '%s  %s\n' "$manifest" dir/manifest.json | sha256sum -c -
python3 - "$manifest" "$image" <<'PY'
import json
from pathlib import Path
import sys
manifest, image = sys.argv[1:]
assert json.loads(Path("image-verified.json").read_text()) == {
    "manifest_digest": "sha256:" + manifest, "config_digest": image,
    "verified_descriptors": 29, "platform": "linux/arm64",
}
PY
if ! docker image inspect "$image" >/dev/null 2>&1; then
  pool=$(realpath -- "${3:?Shared device reservation directory is required for image import}")
  benchmark_lock=$(realpath -- "${4:?Shared benchmark lock is required for image import}")
  [[ -d "$pool" && -f "$benchmark_lock" ]]
  first=0
  last=15
  legacy=
  if [[ -n "${5:-}" ]]; then
    physical=$5
    [[ "$physical" =~ ^[0-7]$ ]]
    first=$((2 * physical))
    last=$((first + 1))
    legacy=$(realpath -- "${6:?The peer legacy device lock directory is required}")
    [[ -d "$legacy" ]]
  fi
  # Coordinate host I/O with the existing launchers without starting an NPU workload.
  for ((device = first; device <= last; ++device)); do
    [[ -f "$pool/$device" ]]
    exec {guard_fd}>>"$pool/$device"
    flock -n "$guard_fd" || exit 73
    if [[ -n "$legacy" ]]; then
      [[ -f "$legacy/device-$device.lock" ]]
      exec {guard_fd}>>"$legacy/device-$device.lock"
      flock -n "$guard_fd" || exit 73
    fi
  done
  exec {benchmark_fd}<>"$benchmark_lock"
  flock -n "$benchmark_fd" || exit 73
  if command -v skopeo >/dev/null 2>&1; then
    ionice -c 3 nice -n 15 skopeo copy "dir:$stage/dir" "docker-daemon:$tag" || exit 78
  else
    # Docker's archive loader accepts compressed layer members and preserves the raw config.
    ionice -c 3 nice -n 15 python3 - "$stage/dir" "$tag" <<'PY' | docker load || exit 78
import io
import json
from pathlib import Path
import sys
import tarfile

directory, tag = Path(sys.argv[1]), sys.argv[2]
image = json.loads((directory / "manifest.json").read_text())
layers = []
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as output:
    config = directory / image["config"]["digest"].removeprefix("sha256:")
    output.add(config, arcname="config.json", recursive=False)
    for number, layer in enumerate(image["layers"]):
        name = f"layer-{number:02d}.tar.gz"
        source = directory / layer["digest"].removeprefix("sha256:")
        output.add(source, arcname=name, recursive=False)
        layers.append(name)
    raw = json.dumps([{"Config": "config.json", "RepoTags": [tag], "Layers": layers}]).encode()
    member = tarfile.TarInfo("manifest.json")
    member.size = len(raw)
    output.addfile(member, io.BytesIO(raw))
PY
  fi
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
