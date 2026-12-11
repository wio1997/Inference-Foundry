#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
mode=${5:-shadow}
cd "$job"
exec {guard}>readback.lock
flock -n "$guard"
[[ ! -e readback.exit && $(cat "$reference/pair.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >readback.exit.next
    mv -- readback.exit.next readback.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
printf '%s\n' staging >readback.phase
python3 -B stage_early_decode_readback.py "$reference/control" "$candidate" native_dspark_worker_v2.py "$mode" >source-binding.json
printf '%s\n' "running-$mode" >readback.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/readiness-recipe" "" 65536 >service-and-bench.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
prefix=TASK18_SHADOW_DECODE_READBACK
if [[ $mode == early ]]; then
    prefix=TASK18_EARLY_DECODE_READBACK
fi
if [[ $mode != native ]]; then
    for rank in $(seq 0 15); do
        grep -qF "$prefix tp=$rank " "$candidate/runtime/baseline/sglang/server.log"
    done
fi
printf '%s\n' validated >readback.phase
