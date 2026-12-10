#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
original=$(realpath -e "$2")
previous=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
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
printf 'waiting-for-cold32-scheduler-exchange-and-audit\n' >trial.phase
driver=$(cat "$previous/trial.pid")
deadline=$((SECONDS + 7200))
until [[ -s "$previous/trial.exit" ]]; do
    ps -p "$driver" -o args= | grep -Fq "$previous/run_cold64_scheduler_shm.sh" || [[ -s "$previous/trial.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$previous/trial.exit") == 0 ]] || exit 77
audit=$(cat "$previous/pair-audit.pid")
until [[ -s "$previous/paired-cold32-shm.json" ]]; do
    ps -p "$audit" -o args= | grep -Fq "$previous" || [[ -s "$previous/paired-cold32-shm.json" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 10
done

python3 -B - "$original" "$previous" <<'PY' >control-selection.json
from pathlib import Path
from hashlib import sha256
import json, sys

original, previous = map(Path, sys.argv[1:])
pair = json.loads((previous / 'paired-cold32-shm.json').read_bytes())
assert pair['control_accepted_sha256'] == '0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c'
assert pair['identical_frozen_inputs'] == 32 and pair['matched_initial_16'] == 16
old = pair['metrics']['control']
new = pair['metrics']['candidate']
target = pair['metrics']['thresholds']
def passes(row):
    return sum(row[k] >= v if k == 'output_tps' else row[k] <= v for k, v in target.items())

selected = (passes(new), new['output_tps']) > (passes(old), old['output_tps'])
control = Path((previous / 'candidate.path').read_text().strip()) if selected else original
accepted = pair['candidate_accepted_sha256'] if selected else pair['control_accepted_sha256']
print(json.dumps({'path': str(control), 'retains_previous_shared_exchange': selected,
                  'accepted_sha256': accepted,'launch_sha256': sha256((control/'launch.sh').read_bytes()).hexdigest(),
                  'inputs_sha256': sha256((control/'inputs.sha256').read_bytes()).hexdigest()},indent=2))
PY
mapfile -t args < <(python3 -B - <<'PY'
import json
data=json.load(open('control-selection.json'))
for key in ('path','launch_sha256','inputs_sha256','accepted_sha256'):
    print(data[key])
PY
)
[[ ${#args[@]} == 4 ]]
control=$(realpath -e "${args[0]}")
printf 'staging-cold32-dynamic-tokenizer\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_cold32_dynamic_tokenizer.py "$control" "$candidate" tokenizer32.json \
    --launch-sha256 "${args[1]}" --inputs-sha256 "${args[2]}" --accepted-sha256 "${args[3]}" >launch-contrast.json

printf 'running-cold32-dynamic-tokenizer\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 32768 >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-32768.json" "$candidate/fixed-answer-32768.json"
accepted=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$candidate/runtime" --profiles 32768 >qualified-sqlite.json.next
mv -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B audit_cold64_tail_tokenizer.py "$control" "$candidate" --input-tokens 32768 >paired-tokenizer.json.next
mv -- paired-tokenizer.json.next paired-tokenizer.json
printf 'cold32-dynamic-tokenizer-verified\n' >trial.phase
