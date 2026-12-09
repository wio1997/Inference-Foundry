#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
stage=$(realpath -e -- "$2")
base=$(realpath -e -- "$3")
fixed_reference=$(realpath -e -- "$4")
coord=$(realpath -e -- "$5")
cd -- "$job"
exec {controller}>spare-run.lock
flock -n "$controller"
[[ ! -e run.exit && ! -e "$stage/formal.phase" ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(hostname) == *910C*10-103 ]]
[[ "$stage" == "$job/candidate."* ]]
exec {node_guard}>>"$coord/baai910c-103-npu.lock"
flock -n "$node_guard" || exit 73
card_guards=()
for physical in {0..7}; do
    exec {card_guard}>>"$coord/baai910c-103-card${physical}.lock"
    flock -n "$card_guard" || exit 73
    card_guards+=("$card_guard")
done
python3 -B - "$coord/baai910c-103-occupancy.json" <<'PY'
from pathlib import Path
import json, sys

status = json.loads(Path(sys.argv[1]).read_bytes())
if status.get("claims") != []:
    raise SystemExit("The host coordinator still records an active claim")
PY

(cd -- "$stage" && sha256sum --check --quiet --strict inputs.sha256)
source "$stage/acquire_910c_node.sh"
npu-smi info >spare-npu-before.txt
task18_910c_node_idle spare-npu-before.txt 4096 || exit 73
[[ -z $(ss -Hl 'sport = :18167') ]] || exit 73
mkdir -p -- "$job/launcher-pool" "$job/launcher-legacy"
printf 'running-spare103-cold32-following-diagnostic\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$base/smoke-reference"     "$job/launcher-pool" "$job/launcher-legacy" "$base/peer-support/recipe" "" 32768     >spare-diagnostic.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$fixed_reference" "$stage/fixed-answer-32768.json"

mapfile -t files < <(find "$stage/runtime/request-trace" -maxdepth 1 -type f -name 'scheduler-*.jsonl' | sort)
(("${#files[@]}" > 0))
sha256sum "${files[@]}" >request-trace.sha256
printf '%s\n' "$stage" >candidate.path
printf 'spare103-cold32-following-diagnostic-collected\n' >run.phase
