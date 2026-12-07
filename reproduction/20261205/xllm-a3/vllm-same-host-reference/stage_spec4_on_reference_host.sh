#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
original=$(realpath -- "$2")
model=$(realpath -- "$3")
tools=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ "$original" == "$root"/foundry-runs/*/vllm ]]
recipe="$root/foundry-reference-verified/reproduction/20261128/width4-steady"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
stage=$(mktemp -d "$root/log/vllm-spec4-reference-host.XXXXXX")
runtime="$stage/foundry-runs/spec4/runtime"
mkdir -p "$runtime"
ln -s "$root/foundry-reference-verified" "$stage/foundry-reference-verified"
cp -- "$tools"/{run_spec4_on_reference_host.sh,run_vllm_four_proposals.sh,prepare_four_proposal_reference.py,verify_vllm_reference_runtime.py,acquire_910c_node.sh,check_recent_ascend_containers.py} "$stage/"

# Isolate writes from the accepted five-proposal run.
tar -C "$original" --exclude=./results --exclude=./baseline --exclude=./client-tmp -cf - . |
    tar -C "$runtime" -xf -

python3 - "$recipe/reproduce.py" "$runtime" "$model" >"$stage/native-five-command.sh" <<'PY'
import hashlib
from pathlib import Path
import runpy
import sys

if not hasattr(hashlib, "file_digest"):
    def file_digest(stream, algorithm):
        digest = hashlib.new(algorithm)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest

    hashlib.file_digest = file_digest

program, runtime, model = sys.argv[1:]
path = Path(program).resolve()
sys.path.insert(0, str(path.parent))
sys.argv = [str(path), "command", "--engine", "vllm", "--runtime-root", runtime,
            "--model-path", model, "--name", "task18-vllm-source-five-proposals", "--check-files"]
runpy.run_path(str(path), run_name="__main__")
PY
python3 -B "$stage/prepare_four_proposal_reference.py" "$stage/native-five-command.sh" "$recipe" "$stage"
python3 -B "$stage/verify_vllm_reference_runtime.py" "$runtime" "$model" "$original/datasets/manifest.json" >"$stage/benchmark-preflight.json"
python3 - "$runtime" <<'PY'
import json
from pathlib import Path
import sys

runtime = Path(sys.argv[1])
(runtime.parent / "prepared.json").write_text(json.dumps({"runtimes": {"vllm": str(runtime)}}) + "\n")
PY
cd -- "$stage"
bash -n run_vllm_four_proposals.sh
bash -n launch-four-proposals.sh
sha256sum ./*.sh ./*.py ./deployment/*.json benchmark-preflight.json preflight.json >SHA256SUMS
printf '0\n' >preflight.exit
printf '%s\n' "$stage"
