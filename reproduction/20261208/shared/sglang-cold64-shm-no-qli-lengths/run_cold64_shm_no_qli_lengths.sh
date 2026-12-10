#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
printf 'staging-mode3-length-omission\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_cold64_shm_no_qli_lengths.py "$control" "$candidate" >launch-contrast.json
printf 'running-cold64-shm-no-qli-lengths\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
accepted=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$candidate/runtime" --profiles 65536 >qualified-sqlite.json.next
mv -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B - "$candidate" "$accepted" <<'PY' >formal-activation.json.next
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

candidate, accepted = map(Path, sys.argv[1:])
raw = accepted.read_bytes()
clock, = (phase['SQLite_timestamp_contract'] for phase in json.loads(raw)['phase_checks']
          if phase['phase'] == 'formal' and phase['input_tokens'] == 65536)
first, last = clock['SQLite_first_request_wall'], clock['SQLite_last_request_wall']
log = (candidate / 'runtime/baseline/sglang/server.log').read_bytes()
entries = {}
for key, pattern in {
    'scheduler': rb'TASK18_DP_SYNC_SHM rank=(\d+) calls=(\d+) wall_ns=(\d+)',
    'mode3_omission': rb'TASK18_MODE3_LENGTH_OMITTED rank=(\d+) layer=\d+ ratio=[12] ordinal=(\d+) wall_ns=(\d+)',
}.items():
    counts = defaultdict(list)
    for match in re.finditer(pattern, log):
        rank, count, wall_ns = map(int, match.groups())
        if first <= wall_ns / 1e9 <= last:
            counts[rank].append(count)
    assert set(counts) == set(range(16)), (key, sorted(set(range(16)) - counts.keys()))
    entries[key] = dict(sorted(counts.items()))
print(json.dumps({'accepted_phases_sha256': sha256(raw).hexdigest(), 'formal_activation': entries}, indent=2))
PY
mv -- formal-activation.json.next formal-activation.json
printf 'cold64-shm-no-qli-lengths-verified\n' >trial.phase
