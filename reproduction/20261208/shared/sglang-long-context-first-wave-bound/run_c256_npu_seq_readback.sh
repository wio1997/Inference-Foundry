#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
prior=$(realpath -e "$2")
reference=$(realpath -e "$3")
selected=$(realpath -e "$4")
pool=$(realpath -e "$5")
legacy=$(realpath -e "$6")
tools=$(realpath -e "$7")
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

printf 'waiting-for-subcall-diagnostic\n' >run.phase
pid=$(cat "$prior/queue.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$prior/queue.exit" ]]; do
    [[ $(readlink -f "/proc/$pid/cwd" 2>/dev/null) == "$prior" || -s "$prior/queue.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$prior/queue.exit") == 0 && $(cat "$prior/run.exit") == 0 ]]
python3 -B - "$prior/interval-audit.json" <<'PY'
import json
from pathlib import Path
import sys
data = json.loads(Path(sys.argv[1]).read_bytes())
assert data["captured_sha256"] == "78cbe08cfa377a5c8134b28f0dc2f80f592c3e967b4c29735b5b5ae4f5e7f102"
assert data["exclusive_host_ms"]["cpu_sequence_lengths"] > 1000
PY
previous=$(realpath -e -- "$(cat "$prior/candidate.path")")
[[ "$previous" == "$prior/candidate."* ]]
! docker inspect "$(cat "$previous/name")" >/dev/null 2>&1 || exit 73

arm=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$arm" >candidate.path
printf 'staging\n' >run.phase
python3 -B stage_c256_npu_seq_readback.py "$reference" "$selected" "$arm" overlap_utils.native.py >source-binding.json
printf 'running-ready-copy\n' >run.phase
bash "$arm/run_sglang_a3_tail_formal.sh" "$arm" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 262144 >candidate.log 2>&1
cmp -- "$selected/fixed-answer-262144.json" "$arm/fixed-answer-262144.json"
python3 -B audit_c256_npu_seq_readback.py "$selected" "$arm" "$tools" >comparison.json.next
mv -f -- comparison.json.next comparison.json
printf 'audited\n' >run.phase
