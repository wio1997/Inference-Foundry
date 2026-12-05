#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
parent="$root/sglang-diagnostic-inputs"
tools="$parent/trace-tools"
test -s "$tools/sglang_scheduler_trace.py"
baseline=$(python3 -c 'import json,glob;x=glob.glob("foundry-runs/*/prepared.json");assert len(x)==1;print(json.load(open(x[0]))["runtimes"]["sglang"])')
fusion=$(cat sglang-fusion-inputs/active-formal-candidate-runtime.txt)
recipe="$root/foundry-reference-verified/reproduction/20261128/width4-steady"
runtime=$(ionice -c 3 nice -n 15 python3 stage_sglang_two_donor_runtime.py "$baseline" "$fusion" "$recipe" "$parent")
scheduler="$runtime/completion_overlays/scheduler.py"
[[ $(sha256sum "$scheduler" | cut -d ' ' -f 1) == 1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990 ]]
python3 "$tools/sglang_scheduler_trace.py" "$scheduler" "$tools/scheduler.py" >"$parent/patch-receipt.json"
python3 -m py_compile "$tools/scheduler.py" run_sglang_mixed_trace_load.py
python3 -B - "$runtime" <<'PY'
from pathlib import Path
import sys

from run_sglang_mixed_trace_load import frozen_requests

for length in (131072, 262144):
    rows, digest = frozen_requests(Path(sys.argv[1]), length)
    print(length, len(rows), digest)
PY
printf '%s\n' "$runtime" > "$parent/active-runtime.txt.next"
mv -f -- "$parent/active-runtime.txt.next" "$parent/active-runtime.txt"
