#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
printf 'staging\n' >run.phase
python3 -B stage_c256_first_prefill.py "$reference" "$stage" >source-binding.json
printf 'running-diagnostic\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 262144 >diagnostic.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-262144.json" "$stage/fixed-answer-262144.json"
python3 -B - "$stage" <<'PY'
import json
from pathlib import Path
import sys

stage = Path(sys.argv[1])
receipt = stage / "runtime/c256-first-prefill/TP4-receipt.json"
raw = json.loads(receipt.read_bytes())
assert raw["profiler_stopped"] and raw["marker_closed"]
assert raw["locally_running_requests"] == 0 and set(raw["global_num_tokens"]) == {8192}
assert raw["tp_rank"] == 4 and raw["attn_dp_rank"] == 1
assert raw["input_prefix_tokens"] in (131072, 139264, 147456)
assert any((receipt.parent / "TP4").rglob("profiler_info_*.json"))
PY
printf 'captured\n' >run.phase
