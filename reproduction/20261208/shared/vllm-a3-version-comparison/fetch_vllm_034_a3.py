"""Stage and verify the official ARM64 A3 image without starting a container."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


REGISTRY = "https://quay.io"
REPO = "ascend/vllm-ascend"
MANIFEST = "49bbf712010a34848db69bfbdf4153c60b007711db76eb313bbe6555a5ccb97c"
CONFIG = "f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30"
MEDIA = "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"


def token():
    query = urlencode({"service": "quay.io", "scope": f"repository:{REPO}:pull"})
    with urlopen(f"{REGISTRY}/v2/auth?{query}", timeout=30) as stream:
        return json.load(stream)["token"]


def fetch(path, authorization, *, accept=MEDIA, offset=0):
    request = Request(f"{REGISTRY}/v2/{REPO}/{path}", headers={"Accept": accept})
    request.add_unredirected_header("Authorization", "Bearer " + authorization)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    return urlopen(request, timeout=40)


def checksum(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def fetch_blob(destination, descriptor):
    digest = descriptor["digest"].split("sha256:", 1)[1]
    size = descriptor["size"]
    final = destination / digest
    if final.is_file() and final.stat().st_size == size and checksum(final) == digest:
        return
    partial = destination / (digest + ".partial")
    for attempt in range(5):
        try:
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset > size or (offset == size and checksum(partial) != digest):
                partial.unlink()
                offset = 0
            if offset < size:
                with fetch("blobs/sha256:" + digest, token(), offset=offset) as response:
                    append = offset > 0 and response.status == 206
                    if append and not response.headers["Content-Range"].startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected blob resume offset")
                    with partial.open("ab" if append else "wb") as stream:
                        for chunk in iter(lambda: response.read(4 << 20), b""):
                            stream.write(chunk)
            if partial.stat().st_size == size and checksum(partial) == digest:
                partial.replace(final)
                print(f"verified {digest} {size}", flush=True)
                return
        except (OSError, ValueError) as exc:
            print(f"retry {digest} {type(exc).__name__}", flush=True)
        if attempt < 4:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Blob failed validation or transfer: {digest}")


def stage(destination):
    destination.mkdir(parents=True, exist_ok=True)
    with fetch("manifests/sha256:" + MANIFEST, token()) as stream:
        raw = stream.read()
    manifest = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == MANIFEST
    assert manifest["config"]["digest"] == "sha256:" + CONFIG
    descriptors = [manifest["config"], *manifest["layers"]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(lambda blob: fetch_blob(destination, blob), descriptors):
            pass
    config = json.loads((destination / CONFIG).read_bytes())
    assert (config["os"], config["architecture"]) == ("linux", "arm64")
    assert "CANN_VERSION=9.3.0" in config["config"]["Env"]
    (destination / "version").write_text("Directory Transport Version: 1.1\n")
    temporary = destination / "manifest.json.next"
    temporary.write_bytes(raw)
    temporary.replace(destination / "manifest.json")
    print(json.dumps({"arm64_manifest": "sha256:" + MANIFEST, "config": "sha256:" + CONFIG,
                      "verified_descriptors": len(descriptors), "cann": "9.3.0"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    stage(parser.parse_args().destination)
