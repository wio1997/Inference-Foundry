#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
archive=$(realpath -- "${1:?Verified diagnostic standby archive is required}")
digest=${2:?Known archive SHA-256 is required}
model=$(realpath -- "${3:?Existing model checkpoint directory is required}")
[[ "$digest" =~ ^[0-9a-f]{64}$ ]]
[[ ! -e log/standby-ready.json ]]
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
tar -xf "$archive" --no-same-owner --no-same-permissions
tar -I zstd -xf runtime.tar.zst --no-same-owner --no-same-permissions \
  --exclude=acquire_910c_node.sh --exclude=run_sglang_mixed_trace.sh \
  --exclude=run_sglang_mixed_trace_load.py
bash -c 'set -e; source "$1"; declare -F task18_910c_node_idle >/dev/null' _ "$root/acquire_910c_node.sh"
mapfile -t controls < <(find sglang-diagnostic-inputs -path '*/peer-trace-bundle.*/model.sha256' -type f)
[[ ${#controls[@]} == 1 ]]
(cd -- "$model" && sha256sum -c "$root/${controls[0]}")
bash -n run_sglang_mixed_trace.sh
mkdir -p log

python3 -B - "$model" "$image" "$digest" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from run_sglang_mixed_trace_load import frozen_requests

root = Path.cwd()
model, image, archive_hash = sys.argv[1:]
metadata = json.loads(Path("stage-metadata.json").read_bytes())
paths = {field: (root / value).resolve() for field, value in metadata.items()}
for field, prefix in (("runtime", "two-donor-runtime."), ("following_tools", "following-batch-tools."),
                      ("profiled_tools", "prefill-device-tools.")):
    path = paths[field]
    assert path.is_dir() and path.parent == root / "sglang-diagnostic-inputs" and path.name.startswith(prefix)
runtime = paths["runtime"]
launch = runtime / "fusion-launch-argv.json"
argv = json.loads(launch.read_bytes())
original, = (value.removesuffix(":/task") for value in argv if value.endswith(":/task"))
model_index, = (i for i, value in enumerate(argv) if value.endswith(":/model:ro"))
argv[model_index] = model + ":/model:ro"
argv = [value.replace(original, str(runtime)) for value in argv]
assert all(Path(argv[i + 1].split(":", 1)[0]).exists()
           for i, value in enumerate(argv) if value == "-v")
pending = launch.with_suffix(".next")
pending.write_text(json.dumps(argv) + "\n")
pending.replace(launch)

inputs = {str(length): frozen_requests(runtime, length)[1] for length in (131072, 262144)}
collectors = {}
for role in ("following_tools", "profiled_tools"):
    tools = paths[role]
    for name in ("scheduler.py", "sglang_scheduler_trace.py", "probe.py", "timeline.py", "brief.py"):
        assert (tools / name).stat().st_size > 0
    collectors[role] = hashlib.sha256((tools / "sglang_scheduler_trace.py").read_bytes()).hexdigest()
    scheduler = tools / "scheduler.py"
    compile(scheduler.read_bytes(), str(scheduler), "exec")

for filename, path in (("trace-runtime.txt", runtime), ("following-mode-tools.txt", paths["following_tools"]),
                       ("prefill-device-tools.txt", paths["profiled_tools"])):
    Path("log", filename).write_text(str(path) + "\n")
ready = {"image": image, "archive_sha256": archive_hash, "input_sha256": inputs,
         "collector_sha256": collectors, "verified_model_control_files": 6,
         "prepared_for_diagnostics": True}
out = Path("log/standby-ready.json")
pending = out.with_suffix(".next")
pending.write_text(json.dumps(ready, indent=2) + "\n")
pending.replace(out)
print(json.dumps(ready))
PY
