#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data=$(realpath -- "$1")
model=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
cd -- "$root"
finish() {
  local status=$?
  printf '%s\n' "$status" >preflight.exit.next
  mv -f -- preflight.exit.next preflight.exit
}
trap finish EXIT
trap 'exit 143' TERM

runtime="$root/foundry-runs/width4-vllm-standby/runtime"
recipe="$root/foundry-reference-verified/reproduction/20261128/width4-steady"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ -s "$recipe/reproduce.py" && -s "$runtime/run_benchmark.py" ]]
printf '%s  %s\n' \
  fe800af98057a884c73dfa30ca2ff8aef58b63253b5c9308e753c79ff6840fb4 run_vllm_reference_single.sh \
  3dddbdd696b902207577aec1c12390d9b1bda1fccbb5e8194677e90edd85b3a6 acquire_910c_node.sh \
  | sha256sum --check --quiet
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
mkdir -p log
python3 prepare_vllm_standby_reference.py "$runtime" "$data" "$model" "$pool" "$legacy" >assets-preflight.json
python3 verify_vllm_reference_runtime.py "$runtime" "$model" "$data/manifest.json" >benchmark-preflight.json

python3 - "$recipe/reproduce.py" "$runtime" "$model" >dry-launch.sh <<'PY'
import hashlib
from pathlib import Path
import runpy
import sys

# Use the same host-Python compatibility as the checked primary launcher.
if not hasattr(hashlib, "file_digest"):
    def file_digest(stream, algorithm):
        digest = hashlib.new(algorithm)
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest
    hashlib.file_digest = file_digest

program, runtime, model = sys.argv[1:]
path = Path(program).resolve()
sys.argv = [str(path), "command", "--engine", "vllm", "--runtime-root", runtime, "--model-path", model,
            "--name", "task18-vllm-standby-preflight", "--check-files"]
sys.path.insert(0, str(path.parent))
runpy.run_path(str(path), run_name="__main__")
PY
python3 - "$recipe" "$runtime" "$model" "$image" <<'PY' >ready.json
import hashlib
import json
from pathlib import Path
import shlex
import sys

recipe, runtime, model = map(Path, sys.argv[1:4])
image = sys.argv[4]
raw = Path("dry-launch.sh").read_bytes()
args = shlex.split(raw.decode())
assert args[:2] == ["docker", "run"] and args[args.index("--entrypoint") + 2] == image
expected = json.loads((recipe / "deployment/vllm-docker.json").read_bytes())
for i, arg in enumerate(expected):
    if i and expected[i - 1] == "-v":
        expected[i] = arg.replace("<TASK_ROOT>", str(runtime), 1).replace("<MODEL_ROOT>", str(model), 1)
    if i and expected[i - 1] == "--name":
        expected[i] = "task18-vllm-standby-preflight"
assert args == expected
prepared = runtime.parent / "prepared.json"
assert not prepared.exists()
prepared.write_text(json.dumps({"runtimes": {"vllm": str(runtime)}}, indent=2) + "\n")
print(json.dumps({"runtime_image": image, "dry_argv_sha256": hashlib.sha256(raw).hexdigest(),
                  "archived_launch_matches": True, "container_started": False}, indent=2))
PY
printf '%s\n' "$model" >model.path
printf '%s\n' "$pool" >pool.path
printf '%s\n' "$legacy" >legacy.path
