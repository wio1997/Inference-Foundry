#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e -- "$1")
model=$(realpath -e -- "$2")
url=$3
archive_sha=$4
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
cd -- "$work"
finish() {
    local result=$?
    printf '%s\n' "$result" >vllm-stage.exit.next
    mv -f -- vllm-stage.exit.next vllm-stage.exit
}
trap finish EXIT
[[ "$(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image")" == "$image arm64" ]]
printf 'receiving-pinned-reference\n' >vllm-stage.phase
curl -fSs --noproxy '*' --connect-timeout 8 --max-time 180 "$url" -o vllm-spec4-stage.tar.next
printf '%s  %s\n' "$archive_sha" vllm-spec4-stage.tar.next | sha256sum --check --strict
mv -f -- vllm-spec4-stage.tar.next vllm-spec4-stage.tar
mkdir vllm-relay-source
tar --no-same-owner --touch -xf vllm-spec4-stage.tar -C vllm-relay-source
(cd vllm-relay-source && sha256sum --check --strict payload.sha256)
mkdir vllm-source
tar --no-same-owner --touch -xzf vllm-relay-source/payload.tar.gz -C vllm-source
mkdir vllm-source/foundry-reference-verified
tar --no-same-owner --touch -xzf vllm-relay-source/recipe.tar.gz -C vllm-source/foundry-reference-verified
donor=$(python3 -B - vllm-source/foundry-runs/spec4/prepared.json <<'PYTHON'
import json
from pathlib import Path
import sys
saved = Path(json.loads(Path(sys.argv[1]).read_bytes())["runtimes"]["vllm"])
if saved.parts[-3:] != ("foundry-runs", "spec4", "runtime"):
    raise ValueError("Unexpected original vLLM runtime root")
print(saved.parents[2])
PYTHON
)
stage=$(mktemp -d "$work/vllm-spec4-node178.XXXXXX")
python3 -B vllm-relay-source/prepare_vllm_peer_reference.py "$work/vllm-source" "$stage" \
    --donor-root "$donor" --model-root "$model" >vllm-stage-contrast.json
(cd "$stage" && sha256sum --check --strict --quiet SHA256SUMS)
python3 -B "$stage/verify_vllm_reference_runtime.py" "$stage/foundry-runs/spec4/runtime" \
    "$model" "$work/verified-datasets-relay/manifest.json" >vllm-stage-runtime-verified.json
printf '%s\n' "$stage" >vllm-stage.path
printf 'reference-and-corpus-verified\n' >vllm-stage.phase
