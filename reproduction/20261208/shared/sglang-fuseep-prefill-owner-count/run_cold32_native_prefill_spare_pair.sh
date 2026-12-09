#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
base=$(realpath -e -- "$2")
fixed=$(realpath -e -- "$3")
coord=$(realpath -e -- "$4")
cd -- "$job"
exec {pair_guard}>pair.lock
flock -n "$pair_guard"
[[ ! -e pair.exit && $(hostname) == *910C*10-103 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

exec {node_guard}>>"$coord/baai910c-103-npu.lock"
flock -n "$node_guard" || exit 73
cards=()
for physical in {0..7}; do
    exec {card_guard}>>"$coord/baai910c-103-card${physical}.lock"
    flock -n "$card_guard" || exit 73
    cards+=("$card_guard")
done
python3 -B - "$coord/baai910c-103-occupancy.json" <<'PY'
import json
from pathlib import Path
import sys
if json.loads(Path(sys.argv[1]).read_bytes()).get("claims") != []:
    raise SystemExit("The existing node coordinator reports a claim")
PY
for arm in candidate control; do
    stage=$(realpath -e -- "$(cat "$arm.path")")
    [[ "$stage" == "$job/$arm."* && ! -e "$stage/formal.phase" ]]
    (cd -- "$stage" && sha256sum --check --strict --quiet inputs.sha256)
done

candidate=$(cat candidate.path)
source "$candidate/acquire_910c_node.sh"
npu-smi info >spare-npu-before.txt
task18_910c_node_idle spare-npu-before.txt 4096 || exit 73
[[ -z $(ss -Hl 'sport = :18167') ]] || exit 73
mkdir -p -- "$job/launcher-pool" "$job/launcher-legacy"
for arm in candidate control; do
    stage=$(cat "$arm.path")
    printf 'running-cold32-native-prefill-%s\n' "$arm" >pair.phase
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$base/smoke-reference"         "$job/launcher-pool" "$job/launcher-legacy" "$base/peer-support/recipe" "" 32768         >"$arm.log" 2>&1
    [[ $(cat "$stage/formal.exit") == 0 ]]
    cmp -- "$fixed" "$stage/fixed-answer-32768.json"
    if [[ "$arm" == candidate ]]; then
        python3 -B - "$stage/runtime/baseline/sglang/server.log" <<'PY'
import re,sys
groups = set()
with open(sys.argv[1]) as logs:
    for line in logs:
        hit = re.search(r"TASK18_NATIVE_PREFILL_HIT rank=(\d+) logical_rows=(\d+) physical_rows=(\d+)", line)
        if hit:
            rank, rows, cap = map(int, hit.groups())
            if not 0 <= rows <= cap <= 2048:
                raise ValueError("The measured native route shape exceeded the validated context")
            groups.add(rank)
if groups != set(range(16)):
    raise ValueError("The Prefill-only branch did not run on all 16 ranks")
PY
    fi
done
printf 'cold32-native-prefill-spare-pair-complete\n' >pair.phase
