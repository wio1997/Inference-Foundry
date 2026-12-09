#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e -- "$1")
cached=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
manifest=$(realpath -e -- "$4")
cd -- "$work"
finish() {
    local code=$?
    printf '%s\n' "$code" >vllm-stage.exit.next
    mv -f -- vllm-stage.exit.next vllm-stage.exit
}
trap finish EXIT
trap 'exit 143' TERM

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s\n' \
    "a5b0cb20bd87b1d8c434f56bb11dd5e55beb0dc155f88cc8caec92d71f675976  $cached/payload.tar.gz" \
    "75c8b507b5946e1dd4064d7cf08db6a8b975294f00161d9635ba699c7fa83061  $cached/recipe.tar.gz" |
    sha256sum --check --strict

source=$(mktemp -d -- "$work/vllm-source.XXXXXX")
target=$(mktemp -d -- "$work/vllm-spec4-fallback.XXXXXX")
tar --no-same-owner --touch -xzf "$cached/payload.tar.gz" -C "$source"
mkdir -- "$source/foundry-reference-verified"
tar --no-same-owner --touch -xzf "$cached/recipe.tar.gz" -C "$source/foundry-reference-verified"
donor=$(python3 -B - "$source/foundry-runs/spec4/prepared.json" <<'PY'
from pathlib import Path
import json
import sys

path = Path(json.loads(Path(sys.argv[1]).read_bytes())['runtimes']['vllm'])
if path.parts[-3:] != ('foundry-runs', 'spec4', 'runtime'):
    raise ValueError('Unexpected retained vLLM runtime layout')
print(path.parents[2])
PY
)
python3 -B "$work/prepare_vllm_peer_reference.py" "$source" "$target" --donor-root "$donor" \
    --model-root "$model" >vllm-stage-contrast.json
(cd -- "$target" && sha256sum --check --strict SHA256SUMS)
runtime="$target/foundry-runs/spec4/runtime"
python3 -B - "$runtime" <<'PY' >steady-jsonl-readers.json
from hashlib import sha256
from pathlib import Path
import json
import sys

root = Path(sys.argv[1]); result = {}
for name in ('validate_requests.py', 'accept_completed_native_profiles.py',
             'analyze_stream_timeline.py', 'verify_timestamps.py'):
    path = root / name
    original = path.read_text()
    old = 'detail.read_text().splitlines()'
    replacement = "detail.read_text().split('\\n')"
    if old not in original and replacement not in original:
        raise ValueError(f'Unknown AISBench JSONL reader in {name}')
    updated = original.replace(old, replacement)
    compile(updated, str(path), 'exec')
    path.write_text(updated)
    result[name] = sha256(path.read_bytes()).hexdigest()
print(json.dumps(result, indent=2))
PY
python3 -B "$target/verify_vllm_reference_runtime.py" "$runtime" "$model" "$manifest" \
    >vllm-stage-runtime-verified.json
printf '%s\n' "$target" >vllm-stage.path
