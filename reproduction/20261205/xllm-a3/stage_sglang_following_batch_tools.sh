#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
runtime=$(realpath -- "${1:?Staged SGLang diagnostic runtime is required}")
mode=${2:-following-mode}
[[ "$mode" == following-mode || "$mode" == copy-ready ]]
parent="$root/sglang-diagnostic-inputs"
[[ "$runtime" == "$parent/two-donor-runtime."* ]]
original="$parent/trace-tools"
scheduler="$runtime/completion_overlays/scheduler.py"
[[ $(sha256sum "$scheduler" | cut -d ' ' -f 1) == 1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990 ]]
[[ $(sha256sum "$original/sglang_scheduler_trace.py" | cut -d ' ' -f 1) == 105805969fb87b4be826831524c75e8d0c80667d8fdad1b9c8a294254250e085 ]]

tools=$(mktemp -d "$parent/following-batch-tools.XXXXXX")
cp -- "$original"/{sglang_scheduler_trace,probe,timeline,brief,vllm_step_evidence}.py "$tools"
patch --batch --forward --fuzz=0 --directory="$tools" -p1 <"$root/sglang-following-batch-trace.patch" >&2
if [[ "$mode" == copy-ready ]]; then
  patch --batch --forward --fuzz=0 --directory="$tools" -p1 <"$root/sglang-following-copy-ready-trace.patch" >&2
fi
PYTHONPATH="$tools" python3 -B -c 'import brief'
python3 "$tools/sglang_scheduler_trace.py" "$scheduler" "$tools/scheduler.py" >"$tools/patch-receipt.json"
python3 -m py_compile "$tools/scheduler.py"
printf '%s\n' "$tools"
