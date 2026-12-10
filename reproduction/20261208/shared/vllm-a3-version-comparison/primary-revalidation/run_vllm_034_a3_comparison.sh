#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
baseline=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=${5:-}
if [[ -n "$legacy" ]]; then
    legacy=$(realpath -e -- "$legacy")
fi
cd "$job"
exec {guard}>comparison.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >comparison.exit.next
    mv -f -- comparison.exit.next comparison.exit
}
trap finish EXIT
trap 'exit 143' TERM

image=sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30
manifest=49bbf712010a34848db69bfbdf4153c60b007711db76eb313bbe6555a5ccb97c
printf 'preparing-identical-serving-recipe\n' >comparison.phase
if [[ -f arm/preflight.exit ]]; then
    [[ $(cat arm/preflight.exit) == 0 && -s serving-contrast.json && ! -e arm/reference.exit ]]
    (cd arm && sha256sum -c --strict --quiet SHA256SUMS)
else
    python3 -B prepare_vllm_034_arm.py "$baseline" "$job/arm" "$model" >serving-contrast.json
fi

if [[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image" 2>/dev/null || true) != "$image linux/arm64" ]]; then
    printf 'waiting-for-digest-verified-image-blobs\n' >comparison.phase
    deadline=$((SECONDS + 14400))
    until python3 -B - "$manifest" "$image" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

manifest, image = sys.argv[1:]
root = Path("dir")
source = root / manifest
if not source.is_file():
    raise SystemExit(75)
raw = source.read_bytes()
assert sha256(raw).hexdigest() == manifest
data = json.loads(raw)
assert data["config"]["digest"] == image
descriptors = [data["config"], *data["layers"]]
paths = [(root / item["digest"][7:], item) for item in descriptors]
if any(not path.is_file() or path.stat().st_size != item["size"] for path, item in paths):
    raise SystemExit(75)
for path, item in paths:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    assert "sha256:" + h.hexdigest() == item["digest"]
config = json.loads((root / image[7:]).read_bytes())
assert (config["os"], config["architecture"]) == ("linux", "arm64")
assert "CANN_VERSION=9.3.0" in config["config"]["Env"]
(root / "version").write_text("Directory Transport Version: 1.1\n")
pending = root / "manifest.json.next"
pending.write_bytes(raw)
pending.replace(root / "manifest.json")
Path("image-verified.json").write_text(json.dumps({"manifest": "sha256:" + manifest, "image": image,
    "verified_descriptors": len(descriptors), "platform": "linux/arm64", "cann": "9.3.0"}) + "\n")
PY
    do
        status=$?
        [[ "$status" == 75 ]] || exit "$status"
        (( SECONDS < deadline )) || exit 75
        sleep 30
    done
    printf 'waiting-for-idle-node-to-import\n' >comparison.phase
    (
        export TASK18_LEGACY_NPU_LOCK_DIR="$legacy" local_tools="$baseline"
        source "$baseline/acquire_910c_node.sh"
        acquire_910c_node "$pool" "$job/import-npu-before.txt" 2700
        printf 'importing-arm64-image\n' >comparison.phase
        if command -v skopeo >/dev/null 2>&1; then
            timeout 1800 nice -n 12 skopeo copy "dir:$job/dir" docker-daemon:task18-vllm-reference:0.34.0rc1-a3 >image-import.log 2>&1
        else
            timeout 1800 nice -n 12 bash -o pipefail -c 'python3 -B write_vllm_docker_archive.py "$1" | docker load' import "$job/dir" >image-import.log 2>&1
        fi
    )
fi
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
timeout 90 docker run --rm --runtime runc --network none --cpus 1 --memory 1400m \
    --entrypoint python3 "$image" -c '
import importlib.metadata as metadata, json, os, platform
assert os.environ["CANN_VERSION"] == "9.3.0" and platform.machine() == "aarch64"
print(json.dumps({n: metadata.version(n) for n in ("vllm", "vllm-ascend", "torch", "torch-npu")}))
' >image-runtime-versions.json
export TASK18_VLLM_SPEC4_PROFILES='32768 65536 131072 262144'
printf 'starting-four-tier-vllm034-same-recipe\n' >comparison.phase
if [[ -n "$legacy" ]]; then
    bash arm/run_spec4_on_reference_host.sh "$job/arm" "$model" "$pool" "$legacy" >four-tier-controller.log 2>&1
else
    export TASK18_VLLM_SPEC4_ROOT="$job/arm" TASK18_LEGACY_NPU_LOCK_DIR="" local_tools="$job/arm"
    export TASK18_MAX_IDLE_HBM_MIB=16384
    timeout --kill-after=60 21600 bash arm/run_vllm_four_proposals.sh "$model" "$pool" "$job/arm/benchmark.lock" >four-tier-controller.log 2>&1
fi
printf 'four-tier-vllm034-collected\n' >comparison.phase
